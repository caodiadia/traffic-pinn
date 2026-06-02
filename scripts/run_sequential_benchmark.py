#!/usr/bin/env python3
"""E1 experiment: independent static UE vs sequential UE with cross-period feedback.

Compares per-period link flows and total VHT (vehicle hours travelled) between:
    - Independent: each period solved as isolated static UE
    - Sequential K=1,2,3: outer iteration with BPR feedback
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from traffic_assignment.bpr import link_travel_time
from traffic_assignment.network import load_sioux_falls
from traffic_assignment.sequential_ue import independent_ue, sequential_ue
from traffic_assignment.time_varying_od import DEFAULT_PROFILE, generate_tv_od


def vht(flows: np.ndarray, times: np.ndarray) -> float:
    """Vehicle-hours travelled: sum_a x_a * t_a."""
    return float((flows * times).sum())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--net-dir", type=Path, default=ROOT / "data" / "sioux_falls")
    parser.add_argument("--n-scenarios", type=int, default=30)
    parser.add_argument("--T", type=int, default=5)
    parser.add_argument("--K-max", type=int, default=3)
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "sequential_benchmark")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    print("Loading Sioux Falls network...")
    net = load_sioux_falls(args.net_dir, download=False)
    profile = DEFAULT_PROFILE[: args.T] / DEFAULT_PROFILE[: args.T].sum()
    rng = np.random.default_rng(args.seed)

    records = []
    for s in range(args.n_scenarios):
        od_tv = generate_tv_od(net.base_od, rng, T=args.T, profile=profile)

        # Independent UE (baseline)
        ind = independent_ue(net, od_tv, target_gap=1e-4)
        ind_vht = sum(
            vht(ind.flows[t], ind.link_times[t]) for t in range(args.T)
        )

        row: dict = {
            "scenario": s,
            "independent_vht": ind_vht,
            "independent_wall_s": ind.wall_time,
            "independent_mean_rel_gap": float(ind.rel_gaps.mean()),
        }

        # Sequential UE for K=1..K_max
        for K in range(1, args.K_max + 1):
            seq = sequential_ue(net, od_tv, K=K, target_gap=1e-4)
            seq_vht = sum(
                vht(seq.flows[t], seq.link_times[t]) for t in range(args.T)
            )
            # Flow deviation from independent (%)
            flow_diff_pct = float(
                np.mean(np.abs(seq.flows - ind.flows) / (ind.flows + 1e-6)) * 100.0
            )
            row[f"seq_K{K}_vht"] = seq_vht
            row[f"seq_K{K}_wall_s"] = seq.wall_time
            row[f"seq_K{K}_flow_diff_pct"] = flow_diff_pct
            row[f"seq_K{K}_mean_rel_gap"] = float(seq.rel_gaps.mean())

        records.append(row)
        if (s + 1) % 10 == 0 or s == 0:
            print(f"  scenario {s + 1}/{args.n_scenarios}  ind_vht={ind_vht:.1f}")

    # ── Aggregate ────────────────────────────────────────────────────────────
    agg: dict = {}
    for K in range(1, args.K_max + 1):
        diffs = [r[f"seq_K{K}_flow_diff_pct"] for r in records]
        vht_chg = [
            (r[f"seq_K{K}_vht"] - r["independent_vht"]) / r["independent_vht"] * 100
            for r in records
        ]
        agg[f"K{K}_mean_flow_diff_pct"] = float(np.mean(diffs))
        agg[f"K{K}_mean_vht_change_pct"] = float(np.mean(vht_chg))
        agg[f"K{K}_mean_wall_s"] = float(np.mean([r[f"seq_K{K}_wall_s"] for r in records]))

    agg["independent_mean_wall_s"] = float(np.mean([r["independent_wall_s"] for r in records]))
    print("\n=== Aggregate ===")
    for k, v in agg.items():
        print(f"  {k}: {v:.4f}")

    # ── Save JSON ─────────────────────────────────────────────────────────────
    out_json = args.out / "sequential_benchmark.json"
    out_json.write_text(json.dumps({"records": records, "aggregate": agg}, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json}")

    # ── Figure 1: Flow difference vs K ───────────────────────────────────────
    Ks = list(range(1, args.K_max + 1))
    diffs_mean = [agg[f"K{K}_mean_flow_diff_pct"] for K in Ks]
    vht_chg_mean = [agg[f"K{K}_mean_vht_change_pct"] for K in Ks]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].bar([str(k) for k in Ks], diffs_mean, color="steelblue")
    axes[0].set_xlabel("Outer iterations K")
    axes[0].set_ylabel("Mean link flow difference vs Independent (%)")
    axes[0].set_title("Sequential vs Independent UE\n(link flow deviation)")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar([str(k) for k in Ks], vht_chg_mean, color="darkorange")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("Outer iterations K")
    axes[1].set_ylabel("VHT change vs Independent (%)")
    axes[1].set_title("Total VHT change from cross-period feedback")
    axes[1].grid(axis="y", alpha=0.3)

    plt.suptitle(
        f"Sioux Falls  T={args.T} periods  N={args.n_scenarios} scenarios",
        fontsize=11,
    )
    plt.tight_layout()
    fig.savefig(args.out / "sequential_vs_independent.png", dpi=150)
    print(f"Saved {args.out / 'sequential_vs_independent.png'}")

    # ── Figure 2: Example period-by-period flow on one scenario ──────────────
    rng2 = np.random.default_rng(args.seed)
    od_ex = generate_tv_od(net.base_od, rng2, T=args.T, profile=profile)
    ind_ex = independent_ue(net, od_ex, target_gap=1e-4)
    seq_ex = sequential_ue(net, od_ex, K=args.K_max, target_gap=1e-4)

    link_idx = int(np.argmax(ind_ex.flows.mean(0)))  # busiest link on average
    fig2, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, args.T + 1), ind_ex.flows[:, link_idx], "o--", label="Independent UE", color="steelblue")
    ax.plot(range(1, args.T + 1), seq_ex.flows[:, link_idx], "s-", label=f"Sequential K={args.K_max}", color="darkorange")
    ax.set_xlabel("Time period")
    ax.set_ylabel("Link flow (vehicles)")
    ax.set_title(f"Link {link_idx}: flow over time (example scenario)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig2.savefig(args.out / "flow_by_period_example.png", dpi=150)
    print(f"Saved {args.out / 'flow_by_period_example.png'}")


if __name__ == "__main__":
    main()

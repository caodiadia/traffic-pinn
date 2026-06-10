#!/usr/bin/env python3
"""Innovation point 3: sensitive links under cross-period BPR feedback."""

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

from traffic_assignment.diagnostics import link_feedback_sensitivity
from traffic_assignment.network import load_sioux_falls
from traffic_assignment.sequential_ue import independent_ue, sequential_ue
from traffic_assignment.time_varying_od import DEFAULT_PROFILE, generate_tv_od


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--net-dir", type=Path, default=ROOT / "data" / "sioux_falls")
    parser.add_argument("--n-scenarios", type=int, default=30)
    parser.add_argument("--T", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--seed", type=int, default=88)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "sensitive_links")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    net = load_sioux_falls(args.net_dir, download=False)
    profile = DEFAULT_PROFILE[: args.T]
    profile = profile / profile.sum()
    rng = np.random.default_rng(args.seed)

    agg_link = np.zeros(net.n_links)
    agg_period = np.zeros(args.T)
    scenarios = []

    for s in range(args.n_scenarios):
        od_tv = generate_tv_od(net.base_od, rng, T=args.T, profile=profile)
        ind = independent_ue(net, od_tv, target_gap=1e-4)
        seq = sequential_ue(net, od_tv, K=1, target_gap=1e-4)
        metrics = link_feedback_sensitivity(ind.flows, seq.flows)
        agg_link += metrics["per_link_mean_abs_diff"]
        agg_period += metrics["per_period_mean_abs_diff"]
        scenarios.append(
            {
                "scenario": s,
                "overall_rel_diff_pct": metrics["overall_mean_rel_diff_pct"],
                "max_link": metrics["max_link_idx"],
                "max_link_diff": metrics["max_link_diff"],
            }
        )

    agg_link /= args.n_scenarios
    agg_period /= args.n_scenarios
    top_idx = np.argsort(agg_link)[::-1][: args.top_k]

    report = {
        "n_scenarios": args.n_scenarios,
        "T": args.T,
        "mean_per_period_abs_diff": agg_period.tolist(),
        "top_links": [
            {
                "link_idx": int(i),
                "init_node": int(net.link_init_node[i]),
                "term_node": int(net.link_term_node[i]),
                "mean_abs_diff": float(agg_link[i]),
            }
            for i in top_idx
        ],
        "scenarios": scenarios,
    }
    (args.out / "sensitive_links_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    # Bar chart: top sensitive links
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    labels = [f"L{int(i)}" for i in top_idx]
    axes[0].barh(labels[::-1], agg_link[top_idx][::-1], color="steelblue")
    axes[0].set_xlabel("Mean |flow_seq - flow_ind| (veh)")
    axes[0].set_title("Top sensitive links (cross-period feedback)")
    axes[0].grid(axis="x", alpha=0.3)

    periods = [f"T{t+1}" for t in range(args.T)]
    axes[1].bar(periods, agg_period, color="coral")
    axes[1].set_ylabel("Mean abs flow diff (veh)")
    axes[1].set_title("Feedback effect by time period")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig_path = args.out / "sensitive_links.png"
    plt.savefig(fig_path, dpi=150)
    plt.close()

    print("=== Sensitive link analysis ===")
    print(f"Per-period mean diff: {agg_period.round(1)}")
    print("Top 5 links:")
    for i in top_idx[:5]:
        print(
            f"  link {i}: {int(net.link_init_node[i])}->{int(net.link_term_node[i])} "
            f"diff={agg_link[i]:.1f}"
        )
    print(f"Saved {args.out / 'sensitive_links_report.json'}")
    print(f"Saved {fig_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Grid network FW scalability benchmark (weekly report Figure 4-1)."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from traffic_assignment.fw import solve_ue
from traffic_assignment.grid_network import build_grid_network


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[5, 8, 10, 12, 15])
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--n-od", type=int, default=3, help="random OD perturbations per size")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "grid_benchmark")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    rng = np.random.default_rng(42)

    for n in args.sizes:
        net = build_grid_network(n, seed=42)
        times, fails = [], 0
        for k in range(args.n_od):
            od = net.base_od.copy()
            mask = od > 0
            od[mask] *= rng.uniform(0.8, 1.2, size=int(mask.sum()))
            t0 = time.perf_counter()
            try:
                res = solve_ue(net, od, max_iter=300, target_gap=1e-3)
                elapsed = time.perf_counter() - t0
                if elapsed > args.timeout:
                    fails += 1
                    times.append(args.timeout)
                else:
                    times.append(elapsed)
            except Exception:
                fails += 1
                times.append(args.timeout)

        row = {
            "n_grid": n,
            "n_nodes": net.n_nodes,
            "n_links": net.n_links,
            "fw_mean_s": float(np.mean(times)),
            "fw_max_s": float(np.max(times)),
            "fail_count": fails,
        }
        rows.append(row)
        print(
            f"Grid {n}x{n}: nodes={row['n_nodes']} links={row['n_links']} "
            f"mean={row['fw_mean_s']:.2f}s max={row['fw_max_s']:.2f}s fail={fails}/{args.n_od}"
        )

    csv_path = args.out / "grid_fw_times.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    ns = [r["n_nodes"] for r in rows]
    means = [r["fw_mean_s"] for r in rows]
    plt.figure(figsize=(7, 4))
    plt.plot(ns, means, "o-", label="FW mean time")
    plt.xlabel("Number of nodes")
    plt.ylabel("Wall time (s)")
    plt.title("Grid network: Frank-Wolfe scalability")
    plt.yscale("log")
    plt.grid(True, alpha=0.3)
    plt.legend()
    fig_path = args.out / "grid_fw_scalability.png"
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    print(f"Saved {csv_path} and {fig_path}")


if __name__ == "__main__":
    main()

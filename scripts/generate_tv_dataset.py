#!/usr/bin/env python3
"""Generate time-varying UE dataset: sequential FW labels for T time periods.

Produces train/val/test .npz files with shapes:
    od   : (N, T, od_dim)   -- upper-triangle OD vectors per period
    flow : (N, T, n_links)  -- FW equilibrium flows per period
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from traffic_assignment.dataset import od_to_vector
from traffic_assignment.network import load_sioux_falls
from traffic_assignment.sequential_ue import sequential_ue
from traffic_assignment.time_varying_od import DEFAULT_PROFILE, generate_tv_od


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "sioux_falls_tv")
    parser.add_argument("--net-dir", type=Path, default=ROOT / "data" / "sioux_falls")
    parser.add_argument("--grid-n", type=int, default=None,
                        help="If set, use n×n grid network instead of Sioux Falls")
    parser.add_argument("--n-train", type=int, default=100)
    parser.add_argument("--n-val", type=int, default=20)
    parser.add_argument("--n-test", type=int, default=30)
    parser.add_argument("--T", type=int, default=5, help="number of time periods")
    parser.add_argument("--K", type=int, default=1, help="outer sequential UE iterations")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--target-gap", type=float, default=1e-3,
                        help="FW convergence tolerance (1e-3 sufficient for surrogate labels)")
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)

    print("Loading network...")
    if args.grid_n is not None:
        from traffic_assignment.grid_network import build_grid_network, save_grid_bundle
        net_dir = args.data_dir / "network"
        net = build_grid_network(args.grid_n, seed=args.seed)
        save_grid_bundle(net, net_dir)
        args.net_dir = net_dir
        print(f"  Grid {args.grid_n}×{args.grid_n}: nodes={net.n_nodes}  links={net.n_links}")
    else:
        net = load_sioux_falls(args.net_dir, download=False)
        print(f"  Sioux Falls: nodes={net.n_nodes}  links={net.n_links}  zones={net.n_zones}")

    profile = DEFAULT_PROFILE[: args.T] / DEFAULT_PROFILE[: args.T].sum()
    print(f"Time periods T={args.T}, profile={profile.round(3)}")
    np.save(args.data_dir / "profile.npy", profile)

    rng = np.random.default_rng(args.seed)
    splits = {"train": args.n_train, "val": args.n_val, "test": args.n_test}

    for split, count in splits.items():
        od_list, flow_list = [], []
        print(f"\nGenerating {split} ({count} scenarios, T={args.T}, K={args.K})...")

        for i in range(count):
            od_tv = generate_tv_od(net.base_od, rng, T=args.T, profile=profile)
            res = sequential_ue(net, od_tv, K=args.K, target_gap=args.target_gap)

            od_vecs = np.stack(
                [od_to_vector(od_tv[t]) for t in range(args.T)], axis=0
            )  # (T, od_dim)
            od_list.append(od_vecs)
            flow_list.append(res.flows.astype(np.float32))  # (T, n_links)

            if (i + 1) % 20 == 0 or i == count - 1:
                print(
                    f"  {i + 1}/{count}  wall={res.wall_time:.2f}s  "
                    f"mean_rel_gap={res.rel_gaps.mean():.2e}"
                )

        od_arr = np.stack(od_list, axis=0).astype(np.float32)   # (N, T, od_dim)
        flow_arr = np.stack(flow_list, axis=0)                    # (N, T, n_links)

        out = args.data_dir / f"{split}.npz"
        np.savez_compressed(out, od=od_arr, flow=flow_arr)
        print(f"  Saved {out}  od={od_arr.shape}  flow={flow_arr.shape}")

    print("\nDone.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Download Sioux Falls, run baseline FW, generate train/val/test datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from traffic_assignment.dataset import od_to_vector, perturb_od_matrix, save_split
from traffic_assignment.fw import solve_ue
from traffic_assignment.network import load_sioux_falls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "sioux_falls")
    parser.add_argument("--n-train", type=int, default=200)
    parser.add_argument("--n-val", type=int, default=30)
    parser.add_argument("--n-test", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--target-gap", type=float, default=1e-3)
    args = parser.parse_args()

    print("Loading Sioux Falls network...")
    net = load_sioux_falls(args.data_dir, download=not args.no_download)
    print(f"  nodes={net.n_nodes}, links={net.n_links}, total OD={net.base_od.sum():.1f}")

    print("Baseline FW on base OD...")
    base = solve_ue(net, net.base_od, max_iter=500, target_gap=args.target_gap)
    print(f"  rel_gap={base.rel_gap:.2e}, iter={base.n_iter}, time={base.wall_time:.3f}s")

    rng = np.random.default_rng(args.seed)
    splits = {"train": args.n_train, "val": args.n_val, "test": args.n_test}

    for split, count in splits.items():
        ods, flows = [], []
        print(f"Generating {split} ({count} samples)...")
        for i in range(count):
            od = perturb_od_matrix(net.base_od, rng)
            res = solve_ue(net, od, max_iter=500, target_gap=args.target_gap)
            ods.append(od_to_vector(od))
            flows.append(res.flow.astype(np.float32))
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{count}  last rel_gap={res.rel_gap:.2e}  t={res.wall_time:.2f}s")

        od_arr = np.stack(ods, axis=0)
        flow_arr = np.stack(flows, axis=0)
        out = args.data_dir / f"{split}.npz"
        save_split(out, od_arr, flow_arr)
        print(f"  saved {out}  shape od={od_arr.shape} flow={flow_arr.shape}")

    print("Done.")


if __name__ == "__main__":
    main()

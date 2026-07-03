#!/usr/bin/env python3
"""Grid + time-varying OD: generate data → train B1 → evaluate.

Example (n=8 grid, smaller sample counts for first run):
  python scripts/run_grid_tv_experiment.py --grid-n 8 --n-train 40 --n-val 10 --n-test 10 --epochs 80
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd: list[str]) -> None:
    print("\n>>", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True, cwd=ROOT)


def main() -> None:
    p = argparse.ArgumentParser(description="Grid + time-varying PINN pipeline")
    p.add_argument("--grid-n", type=int, default=8, help="Grid size n×n")
    p.add_argument("--n-train", type=int, default=50)
    p.add_argument("--n-val", type=int, default=10)
    p.add_argument("--n-test", type=int, default=10)
    p.add_argument("--T", type=int, default=5)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lambda-cons", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--skip-data", action="store_true", help="Skip dataset generation (reuse existing data-dir)")
    p.add_argument(
        "--tag-suffix",
        type=str,
        default="",
        help="Append to grid{n}_tv tag, e.g. r2 → data/grid8_tv_r2",
    )
    p.add_argument(
        "--data-tag-suffix",
        type=str,
        default="",
        help="Override data dir tag suffix (to reuse existing data with a new training run).",
    )
    p.add_argument(
        "--period-weights",
        type=str,
        default="",
        help="Comma-separated per-period loss weights passed to train_surrogate_tv, e.g. '1,1,1,1,3'.",
    )
    args = p.parse_args()

    tag = f"grid{args.grid_n}_tv{args.tag_suffix}"
    data_tag = f"grid{args.grid_n}_tv{args.data_tag_suffix or args.tag_suffix}"
    data_dir = ROOT / "data" / data_tag
    net_dir = data_dir / "network"
    out_dir = ROOT / "outputs" / tag

    if not args.skip_data:
        run([
            PY, "scripts/generate_tv_dataset.py",
            "--data-dir", str(data_dir),
            "--grid-n", str(args.grid_n),
            "--n-train", str(args.n_train),
            "--n-val", str(args.n_val),
            "--n-test", str(args.n_test),
            "--T", str(args.T),
            "--seed", str(args.seed),
        ])

    if not args.skip_train:
        train_cmd = [
            PY, "scripts/train_surrogate_tv.py",
            "--data-dir", str(data_dir),
            "--net-dir", str(net_dir),
            "--epochs", str(args.epochs),
            "--lambda-cons", str(args.lambda_cons),
            "--dataset-seed", str(args.seed),
            "--n-train-source", str(args.n_train),
            "--n-val-source", str(args.n_val),
            "--n-test-source", str(args.n_test),
            "--out", str(out_dir),
        ]
        if args.period_weights:
            train_cmd += ["--period-weights", args.period_weights]
        run(train_cmd)

    run([
        PY, "scripts/eval_surrogate_tv.py",
        "--data-dir", str(data_dir),
        "--net-dir", str(net_dir),
        "--model", str(out_dir / "best_model_tv.pt"),
        "--out", str(out_dir),
    ])

    report = out_dir / "eval_report_tv.json"
    if report.exists():
        summary = {
            "grid_n": args.grid_n,
            "data_dir": str(data_dir),
            "report": json.loads(report.read_text()),
        }
        summary_path = out_dir / "grid_tv_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSummary: {summary_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Ablation: lambda_cons = 0 vs 0.1 for time-varying PINN (B1)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd: list[str]) -> None:
    print("\n>>", " ".join(cmd))
    subprocess.check_call(cmd, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60, help="shorter for ablation sweep")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "sioux_falls_tv")
    parser.add_argument("--base-out", type=Path, default=ROOT / "outputs" / "ablation_tv")
    args = parser.parse_args()

    configs = [
        ("sup_only", 0.0),
        ("sup_cons", 0.1),
    ]
    results = []

    for name, lam in configs:
        out_dir = args.base_out / name
        out_dir.mkdir(parents=True, exist_ok=True)
        run(
            [
                PY,
                str(ROOT / "scripts" / "train_surrogate_tv.py"),
                "--data-dir",
                str(args.data_dir),
                "--epochs",
                str(args.epochs),
                "--lambda-cons",
                str(lam),
                "--out",
                str(out_dir),
            ]
        )
        run(
            [
                PY,
                str(ROOT / "scripts" / "eval_surrogate_tv.py"),
                "--data-dir",
                str(args.data_dir),
                "--model",
                str(out_dir / "best_model_tv.pt"),
                "--out",
                str(out_dir),
                "--n-fw-check",
                "5",
            ]
        )
        report = json.loads((out_dir / "eval_report_tv.json").read_text(encoding="utf-8"))
        results.append({"name": name, "lambda_cons": lam, **report})

    summary_path = args.base_out / "ablation_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== Ablation summary ===")
    for r in results:
        print(
            f"  {r['name']} (lambda={r['lambda_cons']}): "
            f"WMAPE={r.get('wmape_overall_pct', 'n/a')}% "
            f"speedup={r.get('speedup_vs_sequential_fw', 'n/a')}"
        )
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()

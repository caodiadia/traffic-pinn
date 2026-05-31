#!/usr/bin/env python3
"""Fast end-to-end demo: small dataset + short training (for smoke test / weekly draft)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd: list[str]) -> None:
    print("\n>>", " ".join(cmd))
    subprocess.check_call(cmd, cwd=ROOT)


def main():
    data = ROOT / "data" / "sioux_falls_demo"
    out = ROOT / "outputs" / "sioux_falls_demo"
    run(
        [
            PY,
            str(ROOT / "scripts" / "setup_sioux_falls.py"),
            "--data-dir",
            str(data),
            "--n-train",
            "40",
            "--n-val",
            "8",
            "--n-test",
            "10",
        ]
    )
    run(
        [
            PY,
            str(ROOT / "scripts" / "train_surrogate.py"),
            "--data-dir",
            str(data),
            "--epochs",
            "30",
            "--out",
            str(out),
        ]
    )
    run(
        [
            PY,
            str(ROOT / "scripts" / "eval_surrogate.py"),
            "--data-dir",
            str(data),
            "--model",
            str(out / "best_model.pt"),
            "--out",
            str(out),
            "--n-fw-check",
            "5",
        ]
    )
    run([PY, str(ROOT / "scripts" / "run_grid_fw.py"), "--sizes", "5", "8", "10"])
    print("\nDemo complete. See outputs/ and 周报.md")


if __name__ == "__main__":
    main()

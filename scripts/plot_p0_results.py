#!/usr/bin/env python3
"""Summarise P0 experiments: corrected conservation diagnostics and B1/B2 comparison."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
MAIN_B1_DIR = ROOT / "outputs" / "ablation_tv" / "full_supply_lam_0.01"
DEFAULT_B1_DIR = ROOT / "outputs" / "sioux_falls_tv"


def load_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    out = ROOT / "outputs" / "p0_summary"
    out.mkdir(parents=True, exist_ok=True)

    b1_dir = MAIN_B1_DIR if (MAIN_B1_DIR / "eval_report_tv.json").exists() else DEFAULT_B1_DIR
    b1 = load_json(b1_dir / "eval_report_tv.json")
    b2 = load_json(ROOT / "outputs" / "sioux_falls_tv_b2" / "eval_report_tv_b2.json")
    conservation = load_json(ROOT / "outputs" / "conservation_diagnostics" / "conservation_summary.json")

    summary = {
        "conservation": [
            {
                "name": r["name"],
                "wmape_overall_pct": r["wmape_overall_pct"],
                "mape_overall_pct": r["mape_overall_pct"],
                "conservation_mean_abs_residual": r["conservation_mean_abs_residual"],
                "speedup_vs_sequential_fw": r["speedup_vs_sequential_fw"],
            }
            for r in conservation
        ],
        "b1_b2": [
            {
                "name": "B1 OD-only (full-OD supply, lambda=0.01)",
                "wmape_overall_pct": b1["wmape_overall_pct"],
                "mape_overall_pct": b1["mape_overall_pct"],
                "infer_ms_per_scenario": b1["infer_ms_per_scenario"],
                "conservation_mean_abs_residual": b1["conservation_pred"]["mean_abs_residual"],
                "speedup_vs_sequential_fw": b1["speedup_vs_sequential_fw"],
            },
            {
                "name": "B2 OD+phi",
                "wmape_overall_pct": b2["wmape_overall_pct"],
                "mape_overall_pct": b2["mape_overall_pct"],
                "infer_ms_per_scenario": b2["infer_ms_per_scenario"],
                "speedup_vs_sequential_fw": b2["speedup_vs_sequential_fw"],
                "feedback_input": b2["feedback_input"],
            },
        ],
    }
    (out / "p0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    labels_cons = [r["name"].replace("_", "\n") for r in conservation]
    cons_wmape = [r["wmape_overall_pct"] for r in conservation]
    bars = axes[0].bar(labels_cons, cons_wmape, color=["#999999", "#9fc5e8", "#6aa84f", "#f6b26b"])
    axes[0].set_ylabel("Overall WMAPE (%)")
    axes[0].set_title("B1 conservation correction and lambda sweep")
    axes[0].grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, cons_wmape):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.2, f"{val:.2f}%",
                     ha="center", va="bottom", fontsize=9)

    labels = ["B1\nfull-OD", "B2\nOD+phi"]
    wmape = [b1["wmape_overall_pct"], b2["wmape_overall_pct"]]
    speed = [b1["speedup_vs_sequential_fw"], b2["speedup_vs_sequential_fw"]]
    x = range(len(labels))
    bars2 = axes[1].bar(x, wmape, color=["#6d9eeb", "#93c47d"])
    axes[1].set_xticks(list(x), labels)
    axes[1].set_ylabel("Overall WMAPE (%)")
    axes[1].set_title("B1 vs B2 accuracy\n(speedup annotated)")
    axes[1].grid(axis="y", alpha=0.3)
    for bar, val, spd in zip(bars2, wmape, speed):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.2,
                     f"{val:.2f}%\n{spd:.1f}x", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    fig.savefig(out / "p0_summary.png", dpi=150)
    plt.close(fig)

    print(f"Saved {out / 'p0_summary.json'}")
    print(f"Saved {out / 'p0_summary.png'}")


if __name__ == "__main__":
    main()

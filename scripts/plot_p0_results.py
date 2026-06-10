#!/usr/bin/env python3
"""Summarise P0 experiments: ablation and B1/B2 comparison."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    out = ROOT / "outputs" / "p0_summary"
    out.mkdir(parents=True, exist_ok=True)

    b1 = load_json(ROOT / "outputs" / "sioux_falls_tv" / "eval_report_tv.json")
    b2 = load_json(ROOT / "outputs" / "sioux_falls_tv_b2" / "eval_report_tv_b2.json")
    ablation = load_json(ROOT / "outputs" / "ablation_tv" / "ablation_summary.json")

    summary = {
        "ablation": [
            {
                "name": r["name"],
                "lambda_cons": r["lambda_cons"],
                "wmape_overall_pct": r["wmape_overall_pct"],
                "mape_overall_pct": r["mape_overall_pct"],
                "speedup_vs_sequential_fw": r["speedup_vs_sequential_fw"],
            }
            for r in ablation
        ],
        "b1_b2": [
            {
                "name": "B1 OD-only",
                "wmape_overall_pct": b1["wmape_overall_pct"],
                "mape_overall_pct": b1["mape_overall_pct"],
                "infer_ms_per_scenario": b1["infer_ms_per_scenario"],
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

    abl_labels = [f"{r['name']}\nlambda={r['lambda_cons']}" for r in ablation]
    abl_wmape = [r["wmape_overall_pct"] for r in ablation]
    bars = axes[0].bar(abl_labels, abl_wmape, color=["#6d9eeb", "#f6b26b"])
    axes[0].set_ylabel("Overall WMAPE (%)")
    axes[0].set_title("B1 ablation: supervision vs conservation loss")
    axes[0].grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, abl_wmape):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.2, f"{val:.2f}%",
                     ha="center", va="bottom", fontsize=9)

    labels = ["B1\nOD-only", "B2\nOD+phi"]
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

#!/usr/bin/env python3
"""Summarise corrected full-OD conservation-loss experiments."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


CONFIGS = [
    ("old_B1_lambda_0.1", ROOT / "outputs" / "ablation_tv" / "old_B1_lambda_0.1" / "eval_report_tv.json"),
    ("full_supply_lambda_0.001", ROOT / "outputs" / "ablation_tv" / "full_supply_lam_0.001" / "eval_report_tv.json"),
    ("full_supply_lambda_0.01", ROOT / "outputs" / "ablation_tv" / "full_supply_lam_0.01" / "eval_report_tv.json"),
    ("full_supply_lambda_0.1", ROOT / "outputs" / "ablation_tv" / "full_supply_lam_0.1" / "eval_report_tv.json"),
]


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    out = ROOT / "outputs" / "conservation_diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, path in CONFIGS:
        report = load(path)
        rows.append(
            {
                "name": name,
                "wmape_overall_pct": report["wmape_overall_pct"],
                "mape_overall_pct": report["mape_overall_pct"],
                "conservation_mean_abs_residual": report["conservation_pred"]["mean_abs_residual"],
                "conservation_rmse_residual": report["conservation_pred"]["rmse_residual"],
                "conservation_relative_l1_pct": report["conservation_pred"]["relative_l1_residual_pct"],
                "label_mean_abs_residual": report["conservation_label"]["mean_abs_residual"],
                "infer_ms_per_scenario": report["infer_ms_per_scenario"],
                "speedup_vs_sequential_fw": report["speedup_vs_sequential_fw"],
            }
        )

    (out / "conservation_summary.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )

    labels = [r["name"].replace("_", "\n") for r in rows]
    wmape = [r["wmape_overall_pct"] for r in rows]
    cons = [r["conservation_mean_abs_residual"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    bars = axes[0].bar(labels, wmape, color=["#999999", "#9fc5e8", "#6aa84f", "#f6b26b"])
    axes[0].set_ylabel("Overall WMAPE (%)")
    axes[0].set_title("Accuracy under corrected full-OD conservation loss")
    axes[0].grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, wmape):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.15, f"{val:.2f}%",
                     ha="center", va="bottom", fontsize=8)

    bars2 = axes[1].bar(labels, cons, color=["#999999", "#9fc5e8", "#6aa84f", "#f6b26b"])
    axes[1].set_ylabel("Mean abs node residual (veh)")
    axes[1].set_title("Node conservation residual")
    axes[1].grid(axis="y", alpha=0.3)
    for bar, val in zip(bars2, cons):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 8, f"{val:.1f}",
                     ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    fig.savefig(out / "conservation_summary.png", dpi=150)
    plt.close(fig)

    print(f"Saved {out / 'conservation_summary.json'}")
    print(f"Saved {out / 'conservation_summary.png'}")


if __name__ == "__main__":
    main()

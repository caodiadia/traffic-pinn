#!/usr/bin/env python3
"""Generate all figures for advisor meeting report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAIN_B1_DIR = ROOT / "outputs" / "ablation_tv" / "full_supply_lam_0.01"
DEFAULT_B1_DIR = ROOT / "outputs" / "sioux_falls_tv"
sys.path.insert(0, str(ROOT))


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fig_grid_scalability(out_dir: Path) -> None:
    """Figure: Grid FW scalability (log-log)."""
    csv_path = ROOT / "outputs" / "grid_benchmark" / "grid_fw_times.csv"
    if not csv_path.exists():
        print(f"Skip grid scalability: {csv_path} not found")
        return

    import csv
    rows = []
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    nodes = [int(r["n_nodes"]) for r in rows]
    links = [int(r["n_links"]) for r in rows]
    times = [float(r["fw_mean_s"]) for r in rows]
    sizes = [int(r["n_grid"]) for r in rows]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(nodes, times, "o-", color="steelblue", linewidth=2, markersize=7)
    for n, t, s in zip(nodes, times, sizes):
        ax.annotate(f"{s}×{s}", (n, t), textcoords="offset points",
                    xytext=(5, 3), fontsize=8)
    ax.set_xlabel("Number of nodes (log scale)")
    ax.set_ylabel("FW wall time (s, log scale)")
    ax.set_title("Grid network: Frank-Wolfe UE scalability")
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    path = out_dir / "fig_grid_scalability.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def fig_static_surrogate(out_dir: Path) -> None:
    """Figure: Static surrogate accuracy bar chart."""
    report_full = ROOT / "outputs" / "sioux_falls_full" / "eval_report.json"
    report_demo = ROOT / "outputs" / "sioux_falls_demo" / "eval_report.json"

    labels, mapes, speedups = [], [], []
    for path, label in [(report_demo, "Demo\n(40 samples, 30 epochs)"),
                        (report_full, "Full\n(200 samples, 300 epochs)")]:
        if path.exists():
            d = load_json(path)
            labels.append(label)
            mapes.append(d.get("mape_mean_pct", 0))
            speedups.append(d.get("speedup_vs_fw", 0))

    if not labels:
        print("Skip static surrogate figure: no eval reports found")
        return

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    bars = axes[0].bar(labels, mapes, color=["#aec6cf", "#4682b4"])
    axes[0].set_ylabel("MAPE (%)")
    axes[0].set_title("Static surrogate: prediction error\n(lower is better)")
    axes[0].axhline(15, color="red", linestyle="--", alpha=0.6, label="15% target")
    axes[0].legend()
    for bar, v in zip(bars, mapes):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                     f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    axes[0].grid(axis="y", alpha=0.3)

    bars2 = axes[1].bar(labels, speedups, color=["#aec6cf", "#4682b4"])
    axes[1].set_ylabel("Speedup vs FW (×)")
    axes[1].set_title("Inference speedup over FW\n(higher is better)")
    for bar, v in zip(bars2, speedups):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(speedups) * 0.01,
                     f"{v:,.0f}×", ha="center", va="bottom", fontsize=9)
    axes[1].grid(axis="y", alpha=0.3)

    plt.suptitle("Static UE Surrogate (Sioux Falls, MLP + conservation loss)", fontsize=11)
    plt.tight_layout()
    path = out_dir / "fig_static_surrogate.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def fig_sequential_benchmark(out_dir: Path) -> None:
    """Figure: Independent vs sequential UE comparison."""
    bench_path = ROOT / "outputs" / "sequential_benchmark" / "sequential_benchmark.json"
    if not bench_path.exists():
        print(f"Skip sequential benchmark figure: {bench_path} not found")
        return

    data = load_json(bench_path)
    agg = data["aggregate"]

    Ks = [k for k in [1, 2, 3] if f"K{k}_mean_flow_diff_pct" in agg]
    if not Ks:
        return

    diffs = [agg[f"K{k}_mean_flow_diff_pct"] for k in Ks]
    vht_chg = [agg[f"K{k}_mean_vht_change_pct"] for k in Ks]
    walls = [agg[f"K{k}_mean_wall_s"] for k in Ks]
    ind_wall = agg["independent_mean_wall_s"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    axes[0].bar([f"K={k}" for k in Ks], diffs, color="steelblue")
    axes[0].set_ylabel("Mean flow deviation vs Independent (%)")
    axes[0].set_title("Flow difference\n(cross-period feedback effect)")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar([f"K={k}" for k in Ks], vht_chg, color="darkorange")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("VHT change vs Independent (%)")
    axes[1].set_title("Total VHT change\n(negative = lower system cost)")
    axes[1].grid(axis="y", alpha=0.3)

    axes[2].bar(["Independent"] + [f"K={k}" for k in Ks],
                [ind_wall] + walls, color=["#cccccc"] + ["#6aaa96"] * len(Ks))
    axes[2].set_ylabel("Wall time (s)")
    axes[2].set_title("Computational cost\nper scenario")
    axes[2].grid(axis="y", alpha=0.3)

    plt.suptitle("Sequential vs Independent UE (Sioux Falls, T=5 periods)", fontsize=11)
    plt.tight_layout()
    path = out_dir / "fig_sequential_benchmark.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def fig_tv_surrogate(out_dir: Path) -> None:
    """Figure: Time-varying PINN surrogate evaluation."""
    b1_dir = MAIN_B1_DIR if (MAIN_B1_DIR / "eval_report_tv.json").exists() else DEFAULT_B1_DIR
    report_path = b1_dir / "eval_report_tv.json"
    if not report_path.exists():
        print(f"Skip TV surrogate figure: {report_path} not found")
        return

    d = load_json(report_path)
    wmapes_by_period = d.get("wmape_by_period_pct", d.get("mape_by_period_pct", []))
    T = d.get("T", len(wmapes_by_period))

    period_labels_named = ["Off-peak", "Rising", "Peak", "Falling", "Post-peak"][:T]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].bar(period_labels_named, wmapes_by_period, color="steelblue")
    wmape_overall = d.get("wmape_overall_pct", d.get("mape_overall_pct", 0))
    axes[0].axhline(wmape_overall, color="red", linestyle="--",
                    label=f"Overall WMAPE {wmape_overall:.2f}%")
    axes[0].set_ylabel("WMAPE (%)")
    axes[0].set_title("TV Surrogate WMAPE per time period")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # Speed comparison
    labels_spd = ["Sequential FW\n(T periods)", "PINN Inference\n(T periods)"]
    fw_s = d.get("fw_sequential_mean_s", 0)
    pinn_ms = d.get("infer_ms_per_scenario", 0)
    vals = [fw_s * 1000, pinn_ms]
    colors = ["#aec6cf", "#4682b4"]
    bars = axes[1].bar(labels_spd, vals, color=colors)
    axes[1].set_ylabel("Time per scenario (ms)")
    axes[1].set_title(f"Speed: FW vs PINN ({T} periods)\nSpeedup: {d.get('speedup_vs_sequential_fw', 0):.0f}×")
    axes[1].set_yscale("log")
    for bar, v in zip(bars, vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.1,
                     f"{v:.1f} ms", ha="center", va="bottom", fontsize=9)
    axes[1].grid(axis="y", alpha=0.3)

    plt.suptitle("Time-Varying PINN Surrogate (B1 model, Sioux Falls)", fontsize=11)
    plt.tight_layout()
    path = out_dir / "fig_tv_surrogate.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def fig_training_curve(out_dir: Path) -> None:
    """Figure: Training loss curves for static and TV surrogate."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    for ax, hist_path, label in [
        (axes[0], ROOT / "outputs" / "sioux_falls_full" / "history.json", "Static surrogate"),
        (axes[1], (MAIN_B1_DIR if (MAIN_B1_DIR / "history_tv.json").exists() else DEFAULT_B1_DIR) / "history_tv.json", "TV surrogate (B1)"),
    ]:
        if not hist_path.exists():
            ax.set_title(f"{label}\n(no history found)")
            continue
        history = load_json(hist_path)
        epochs = [h["epoch"] for h in history]
        train_l = [h["train"] for h in history]
        val_l = [h["val"] for h in history]
        ax.semilogy(epochs, train_l, label="Train")
        ax.semilogy(epochs, val_l, label="Val", linestyle="--")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE loss (log scale)")
        ax.set_title(f"{label}\nLoss curve")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    path = out_dir / "fig_training_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    out_dir = ROOT / "outputs" / "advisor_report"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Generating advisor report figures ===\n")
    fig_grid_scalability(out_dir)
    fig_static_surrogate(out_dir)
    fig_sequential_benchmark(out_dir)
    fig_tv_surrogate(out_dir)
    fig_training_curve(out_dir)
    print(f"\nAll figures saved to {out_dir}")


if __name__ == "__main__":
    main()

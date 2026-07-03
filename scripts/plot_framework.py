#!/usr/bin/env python3
"""Draw method framework figure (Fig. 1): pipeline + B1 MLP architecture."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "figures" / "fig_framework.png"

# Nature-style palette
C_OFF = "#4A7EBB"
C_ON = "#3D8C40"
C_DIAG = "#D97B35"
C_NN = "#6B5B95"
C_BG = "#F7F9FC"


def box(ax, xy, w, h, text, *, fc="#E8F0FE", ec="#3366CC", fs=8.5, bold=False):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        linewidth=1.1, edgecolor=ec, facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fs,
        fontweight="bold" if bold else "normal",
    )


def arrow(ax, start, end, color="#444444"):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=11,
        linewidth=1.1, color=color, connectionstyle="arc3,rad=0.0",
    ))


def draw_mlp_architecture(ax, x0, y0, w, h):
    """Shared MLP (B1): OD vector → 4×(Linear+LN+ReLU) → link flows."""
    ax.add_patch(Rectangle((x0, y0), w, h, facecolor=C_BG, edgecolor=C_NN, linewidth=1.2, linestyle="--"))
    ax.text(x0 + w / 2, y0 + h - 0.02, "B1 shared MLP (per period t, same θ)",
            ha="center", va="top", fontsize=9, fontweight="bold", color=C_NN)

    layer_w = 0.11
    gap = 0.04
    ly = y0 + 0.12
    lh = h - 0.22
    labels = [
        "OD(t)\nd_OD",
        "Linear\n256",
        "LN+ReLU",
        "Linear\n256",
        "LN+ReLU",
        "…×4",
        "Linear\n|A|",
        "ReLU\nx̂(t)",
    ]
    n = len(labels)
    total_w = n * layer_w + (n - 1) * gap
    lx = x0 + (w - total_w) / 2
    colors = [C_OFF] + [C_NN] * (n - 2) + [C_ON]

    for i, (lab, col) in enumerate(zip(labels, colors)):
        xi = lx + i * (layer_w + gap)
        if i == 0 or i == n - 1:
            box(ax, (xi, ly), layer_w, lh, lab, fc="white", ec=col, fs=7.5, bold=(i == 0))
        else:
            box(ax, (xi, ly), layer_w, lh, lab, fc="#F0EBF5" if col == C_NN else "white", ec=col, fs=7)

    for i in range(n - 1):
        x1 = lx + (i + 1) * layer_w + i * gap
        x2 = lx + (i + 1) * (layer_w + gap)
        arrow(ax, (x1, ly + lh / 2), (x2, ly + lh / 2), color=C_NN)

    ax.text(x0 + w / 2, y0 + 0.03,
            "Loss: L = MSE(x̂, x_FW) + λ·||B_out x̂ − B_in x̂ − s||²  (full-OD supply s)",
            ha="center", va="bottom", fontsize=7.5, color="#333333")


def draw_period_fan_in(ax, cx, cy, r=0.035):
    """T=5 periods fan into shared MLP."""
    for i, lab in enumerate(["t=1", "t=2", "t=3", "t=4", "t=5"]):
        angle = 90 + (i - 2) * 22
        rad = angle * 3.14159 / 180
        px = cx + r * 1.8 * math.cos(rad)
        py = cy + r * 1.8 * math.sin(rad)
        circ = Circle((px, py), r, facecolor=C_OFF, edgecolor="white", linewidth=0.8, alpha=0.9)
        ax.add_patch(circ)
        ax.text(px, py, lab, ha="center", va="center", fontsize=6, color="white", fontweight="bold")
        arrow(ax, (px, py - r), (cx, cy - 0.06), color=C_OFF)


def main() -> None:
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(0.5, 0.97, "Fig.1  Quasi-dynamic sequential UE + time-varying PINN surrogate",
            ha="center", fontsize=13, fontweight="bold")

    # ── Row A: three-stage pipeline ─────────────────────────────
    ax.text(0.08, 0.90, "A. Three-stage workflow", fontsize=10, fontweight="bold", color="#333")

    box(ax, (0.02, 0.72), 0.28, 0.14,
        "① Offline labels\nTime-varying OD q(r,s,t)\nAlg.1 Seq. FW → x_FW(a,t)",
        fc="#E3EDF7", ec=C_OFF, bold=True)
    box(ax, (0.36, 0.72), 0.28, 0.14,
        "② Surrogate training\nAlg.2 B1: L_sup + λ·L_cons\nfull-OD node supply s",
        fc="#F0EBF5", ec=C_NN, bold=True)
    box(ax, (0.70, 0.72), 0.28, 0.14,
        "③ Online inference\n{Q(t)} → one forward\nx̂ ≈ x_FW (~0.22 ms)",
        fc="#E5F2E6", ec=C_ON, bold=True)
    arrow(ax, (0.30, 0.79), (0.36, 0.79), C_OFF)
    arrow(ax, (0.64, 0.79), (0.70, 0.79), C_NN)

    box(ax, (0.36, 0.56), 0.28, 0.10,
        "Diagnostics\nInd. vs seq. UE\nFlowDiff · PDI · LSI",
        fc="#FFF0E5", ec=C_DIAG)
    arrow(ax, (0.50, 0.72), (0.50, 0.66), C_DIAG)

    # ── Row B: neural network logic ─────────────────────────────
    ax.text(0.08, 0.50, "B. B1 network logic (shared MLP, parallel over t)", fontsize=10, fontweight="bold", color="#333")

    draw_period_fan_in(ax, 0.14, 0.38)
    ax.text(0.14, 0.28, "Multi-period OD\n(B, T, d_OD)", ha="center", fontsize=8, color=C_OFF)

    arrow(ax, (0.20, 0.38), (0.26, 0.38), C_OFF)
    ax.text(0.23, 0.41, "reshape\nB·T", ha="center", fontsize=7, color="#666")

    draw_mlp_architecture(ax, 0.26, 0.22, 0.68, 0.26)

    arrow(ax, (0.94, 0.35), (0.97, 0.35), C_ON)
    box(ax, (0.88, 0.30), 0.10, 0.10, "Output\n(B,T,|A|)", fc="#E5F2E6", ec=C_ON, fs=8)

    # ── Row C: cross-period feedback (quasi-dynamic) ────────────
    ax.text(0.08, 0.16, "C. Inter-period BPR feedback (teacher / baseline)", fontsize=10, fontweight="bold", color="#333")

    box(ax, (0.02, 0.02), 0.22, 0.10, "x(a,t−1)", fc="white", ec=C_OFF, fs=8)
    box(ax, (0.26, 0.02), 0.24, 0.10, "φ(a,t)=1+α[x/c]^β\nt_eff = t0·φ", fc="white", ec=C_OFF, fs=7.5)
    box(ax, (0.52, 0.02), 0.20, 0.10, "FW UE\nQ(t)", fc="white", ec=C_OFF, fs=8)
    box(ax, (0.74, 0.02), 0.22, 0.10, "x_seq(a,t)\n→ next t", fc="white", ec=C_OFF, fs=8)
    arrow(ax, (0.24, 0.07), (0.26, 0.07))
    arrow(ax, (0.50, 0.07), (0.52, 0.07))
    arrow(ax, (0.72, 0.07), (0.74, 0.07))
    ax.annotate("", xy=(0.96, 0.07), xytext=(0.96, 0.12),
                arrowprops=dict(arrowstyle="-|>", color=C_OFF, lw=1.1))
    ax.plot([0.96, 0.96, 0.02, 0.02], [0.12, 0.14, 0.14, 0.12], color=C_OFF, lw=1.0, linestyle="--")

    ax.text(0.5, 0.005,
            "Sioux Falls: WMAPE 5.09% | speedup 85.74× vs seq. FW | FlowDiff 38.47% (E1)",
            ha="center", fontsize=8, color="#555555")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()

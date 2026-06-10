"""Diagnostics for sequential vs independent UE (innovation point 3)."""

from __future__ import annotations

import numpy as np

from .network import TrafficNetwork


def bpr_impedance_ratio(
    network: TrafficNetwork,
    prev_flow: np.ndarray,
) -> np.ndarray:
    """phi_a = t_eff / t0 from previous-period flow (t0_scale feedback)."""
    return 1.0 + network.bpr_alpha * (
        prev_flow / (network.capacity + 1e-10)
    ) ** network.bpr_beta


def phi_trajectory_from_flows(
    network: TrafficNetwork,
    flows: np.ndarray,
) -> np.ndarray:
    """Build (T, n_links) impedance ratios used as B2 inputs.

    Period 0 uses phi=1 (no prior congestion).
    """
    T, n_links = flows.shape
    phi = np.ones((T, n_links), dtype=np.float64)
    for t in range(1, T):
        phi[t] = bpr_impedance_ratio(network, flows[t - 1])
    return phi


def link_feedback_sensitivity(
    ind_flows: np.ndarray,
    seq_flows: np.ndarray,
) -> dict:
    """
    Compare independent vs sequential flows.

    Args:
        ind_flows, seq_flows: (T, n_links)

    Returns:
        dict with per-link mean abs diff, per-period mean diff, total metrics.
    """
    assert ind_flows.shape == seq_flows.shape
    diff = np.abs(seq_flows - ind_flows)
    per_link = diff.mean(axis=0)  # (n_links,)
    per_period = diff.mean(axis=1)  # (T,)
    rel = diff / (ind_flows + 1e-6)
    return {
        "per_link_mean_abs_diff": per_link,
        "per_period_mean_abs_diff": per_period,
        "per_link_mean_rel_diff_pct": rel.mean(axis=0) * 100.0,
        "overall_mean_rel_diff_pct": float(rel.mean() * 100.0),
        "max_link_idx": int(per_link.argmax()),
        "max_link_diff": float(per_link.max()),
    }

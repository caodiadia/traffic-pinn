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


def node_conservation_metrics(
    flows: np.ndarray,
    supplies: np.ndarray,
    incidence_out: np.ndarray,
    incidence_in: np.ndarray,
    eps: float = 1e-8,
) -> dict:
    """Node-level flow conservation residual metrics.

    Args:
        flows: (..., n_links) link-flow array.
        supplies: (..., n_nodes) net node supply, production minus attraction.
        incidence_out/in: (n_nodes, n_links) incidence matrices.
        eps: denominator guard for relative residual.

    Returns:
        Mean absolute residual, RMSE residual, and relative L1 residual (%).
    """
    flow_2d = np.ascontiguousarray(
        np.asarray(flows, dtype=np.float64).reshape(-1, flows.shape[-1])
    )
    supply_2d = np.ascontiguousarray(
        np.asarray(supplies, dtype=np.float64).reshape(-1, supplies.shape[-1])
    )
    incidence_net = np.ascontiguousarray(
        np.asarray(incidence_out, dtype=np.float64)
        - np.asarray(incidence_in, dtype=np.float64)
    )
    net_flow = np.sum(flow_2d[:, None, :] * incidence_net[None, :, :], axis=2)
    residual = net_flow - supply_2d
    return {
        "mean_abs_residual": float(np.mean(np.abs(residual))),
        "rmse_residual": float(np.sqrt(np.mean(residual ** 2))),
        "relative_l1_residual_pct": float(
            np.sum(np.abs(residual)) / (np.sum(np.abs(supply_2d)) + eps) * 100.0
        ),
    }


def supplies_from_od_vectors(od_vectors: np.ndarray, n_zones: int) -> np.ndarray:
    """Convert upper-triangular OD vectors to node net-supply vectors."""
    od_2d = np.asarray(od_vectors).reshape(-1, od_vectors.shape[-1])
    tri = np.triu_indices(n_zones)
    supplies = []
    for vec in od_2d:
        od = np.zeros((n_zones, n_zones), dtype=np.float64)
        od[tri] = vec
        supplies.append(od.sum(axis=1) - od.sum(axis=0))
    return np.stack(supplies, axis=0).reshape(*od_vectors.shape[:-1], n_zones)


def supplies_from_od_matrices(od_matrices: np.ndarray) -> np.ndarray:
    """Convert full OD matrices to net node supplies."""
    od = np.asarray(od_matrices, dtype=np.float64)
    return od.sum(axis=-1) - od.sum(axis=-2)

"""Bureau of Public Roads (BPR) link performance functions."""

from __future__ import annotations

import numpy as np


def link_travel_time(
    flow: np.ndarray,
    free_flow_time: np.ndarray,
    capacity: np.ndarray,
    alpha: float = 0.15,
    beta: float = 4.0,
) -> np.ndarray:
    """Travel time t_a = t0 * (1 + alpha * (x/cap)^beta)."""
    ratio = np.maximum(flow, 0.0) / np.maximum(capacity, 1e-9)
    return free_flow_time * (1.0 + alpha * np.power(ratio, beta))


def beckmann_integral(
    flow: np.ndarray,
    free_flow_time: np.ndarray,
    capacity: np.ndarray,
    alpha: float = 0.15,
    beta: float = 4.0,
) -> float:
    """Integral term for Beckmann objective (static UE)."""
    ratio = np.maximum(flow, 0.0) / np.maximum(capacity, 1e-9)
    return float(
        np.sum(
            free_flow_time
            * (
                np.maximum(flow, 0.0)
                + alpha
                / (beta + 1.0)
                * capacity
                * np.power(ratio, beta + 1.0)
            )
        )
    )

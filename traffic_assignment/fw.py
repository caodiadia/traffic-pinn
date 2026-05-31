"""Frank-Wolfe algorithm for static user equilibrium (UE)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .bpr import beckmann_integral, link_travel_time
from .shortest_path import all_or_nothing


@dataclass
class UEResult:
    flow: np.ndarray
    link_times: np.ndarray
    rel_gap: float
    n_iter: int
    converged: bool
    wall_time: float
    beckmann: float


def relative_gap(flow: np.ndarray, aux_flow: np.ndarray, link_times: np.ndarray) -> float:
    """Standard UE relative gap."""
    denom = np.sum(flow * link_times)
    if denom <= 1e-12:
        return 0.0
    num = np.sum((flow - aux_flow) * link_times)
    return float(max(num / denom, 0.0))


def solve_ue(
    network,
    od_matrix: np.ndarray,
    *,
    max_iter: int = 500,
    target_gap: float = 1e-4,
    step_rule: str = "diminishing",
) -> UEResult:
    """
    Link-based Frank-Wolfe UE.
    step_rule: 'diminishing' uses 2/(k+2); 'line_search' uses golden-section on [0,1].
    """
    t0 = time.perf_counter()
    alpha_bpr = network.bpr_alpha
    beta_bpr = network.bpr_beta

    flow = all_or_nothing(
        network,
        network.free_flow_time.copy(),
        od_matrix,
    )

    rel_g = np.inf
    converged = False
    aux = flow.copy()

    for k in range(max_iter):
        link_times = link_travel_time(
            flow, network.free_flow_time, network.capacity, alpha_bpr, beta_bpr
        )
        aux = all_or_nothing(network, link_times, od_matrix)
        rel_g = relative_gap(flow, aux, link_times)
        if rel_g <= target_gap:
            converged = True
            break

        if step_rule == "line_search":
            step = _line_search_step(
                flow, aux, network, alpha_bpr, beta_bpr, link_times, aux
            )
        else:
            step = 2.0 / (k + 2.0)

        flow = (1.0 - step) * flow + step * aux

    link_times = link_travel_time(
        flow, network.free_flow_time, network.capacity, alpha_bpr, beta_bpr
    )
    beck = beckmann_integral(flow, network.free_flow_time, network.capacity, alpha_bpr, beta_bpr)
    return UEResult(
        flow=flow,
        link_times=link_times,
        rel_gap=float(rel_g),
        n_iter=k + 1,
        converged=converged,
        wall_time=time.perf_counter() - t0,
        beckmann=beck,
    )


def _line_search_step(
    flow: np.ndarray,
    direction: np.ndarray,
    network,
    alpha_bpr: float,
    beta_bpr: float,
    link_times: np.ndarray,
    aux_flow: np.ndarray,
) -> float:
    """Minimize relative gap along convex combination (approximate)."""
    best_step = 1.0
    best_gap = relative_gap(flow, aux_flow, link_times)
    for step in np.linspace(0.05, 1.0, 20):
        trial = (1.0 - step) * flow + step * direction
        lt = link_travel_time(
            trial, network.free_flow_time, network.capacity, alpha_bpr, beta_bpr
        )
        gap = relative_gap(trial, aux_flow, lt)
        if gap < best_gap:
            best_gap = gap
            best_step = step
    return best_step

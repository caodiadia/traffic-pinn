"""Sequential (quasi-dynamic) UE solver: T periods with cross-period link impedance feedback."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np

from .bpr import link_travel_time
from .fw import UEResult, solve_ue
from .network import TrafficNetwork


@dataclass
class SequentialUEResult:
    flows: np.ndarray       # (T, n_links)  equilibrium flow per period
    link_times: np.ndarray  # (T, n_links)  BPR travel times at equilibrium
    rel_gaps: np.ndarray    # (T,)          per-period Wardrop relative gap
    n_iters: np.ndarray     # (T,)          FW iterations per period
    wall_time: float        # total wall-clock seconds
    n_outer: int            # outer iterations actually run
    converged: bool         # outer loop converged within tol
    outer_residual: float   # final ||flows_new - flows_old|| / ||flows_old||


def sequential_ue(
    network: TrafficNetwork,
    od_tv: np.ndarray,
    *,
    K: int = 3,
    max_inner_iter: int = 500,
    target_gap: float = 1e-4,
    outer_tol: float = 1e-3,
    feedback_mode: str = "t0_scale",
    verbose: bool = False,
) -> SequentialUEResult:
    """Quasi-dynamic sequential static user equilibrium.

    For outer iteration k = 1..K:
        For period t = 1..T:
            1. Build modified network using BPR impedance from x^(t-1, k)
               (period 0 uses free-flow as initial reference).
            2. Solve static Wardrop UE sub-problem via Frank-Wolfe.
    Stops early when outer flow difference < outer_tol.

    Args:
        network: static traffic network (BPR parameters, topology).
        od_tv: (T, n_zones, n_zones) time-varying OD matrices.
        K: maximum outer iterations.
        max_inner_iter: FW iteration cap per sub-problem.
        target_gap: FW convergence criterion (relative gap).
        outer_tol: outer convergence threshold on normalized flow change.
        feedback_mode: 't0_scale' scales free-flow time by BPR factor of
            previous period; 'cap_scale' scales capacity by inverse factor.
        verbose: print per-period progress.

    Returns:
        SequentialUEResult with per-period flows, times, and diagnostics.
    """
    T = od_tv.shape[0]
    n_links = network.n_links

    flows = np.zeros((T, n_links), dtype=np.float64)
    all_link_times = np.zeros((T, n_links), dtype=np.float64)
    all_rel_gaps = np.zeros(T)
    all_n_iters = np.zeros(T, dtype=int)

    t_start = time.perf_counter()
    outer_residual = np.inf
    final_k = 0

    for k in range(K):
        flows_prev = flows.copy()

        for t in range(T):
            # Cross-period BPR feedback from the immediately preceding period
            prev_flow = flows[t - 1] if t > 0 else np.zeros(n_links)
            net_t = _apply_feedback(network, prev_flow, feedback_mode)

            res = solve_ue(
                net_t, od_tv[t],
                max_iter=max_inner_iter,
                target_gap=target_gap,
            )
            flows[t] = res.flow
            all_link_times[t] = res.link_times
            all_rel_gaps[t] = res.rel_gap
            all_n_iters[t] = res.n_iter

            if verbose:
                print(
                    f"  outer={k + 1}  period={t + 1}  "
                    f"rel_gap={res.rel_gap:.2e}  iter={res.n_iter}"
                )

        # Check outer convergence (skip on first pass)
        norm_prev = np.linalg.norm(flows_prev)
        if norm_prev > 1e-10:
            outer_residual = float(
                np.linalg.norm(flows - flows_prev) / norm_prev
            )
        final_k = k + 1
        if outer_residual < outer_tol and k > 0:
            if verbose:
                print(f"  Outer converged at k={k + 1}, residual={outer_residual:.2e}")
            break

    return SequentialUEResult(
        flows=flows,
        link_times=all_link_times,
        rel_gaps=all_rel_gaps,
        n_iters=all_n_iters,
        wall_time=time.perf_counter() - t_start,
        n_outer=final_k,
        converged=outer_residual < outer_tol,
        outer_residual=float(outer_residual),
    )


def independent_ue(
    network: TrafficNetwork,
    od_tv: np.ndarray,
    *,
    max_inner_iter: int = 500,
    target_gap: float = 1e-4,
) -> SequentialUEResult:
    """Solve each time period as an independent static UE (no cross-period feedback).

    This is the naive baseline for comparison with sequential_ue.
    """
    T = od_tv.shape[0]
    n_links = network.n_links

    flows = np.zeros((T, n_links), dtype=np.float64)
    all_link_times = np.zeros((T, n_links), dtype=np.float64)
    all_rel_gaps = np.zeros(T)
    all_n_iters = np.zeros(T, dtype=int)

    t_start = time.perf_counter()
    for t in range(T):
        res = solve_ue(network, od_tv[t], max_iter=max_inner_iter, target_gap=target_gap)
        flows[t] = res.flow
        all_link_times[t] = res.link_times
        all_rel_gaps[t] = res.rel_gap
        all_n_iters[t] = res.n_iter

    return SequentialUEResult(
        flows=flows,
        link_times=all_link_times,
        rel_gaps=all_rel_gaps,
        n_iters=all_n_iters,
        wall_time=time.perf_counter() - t_start,
        n_outer=1,
        converged=True,
        outer_residual=0.0,
    )


def _apply_feedback(
    network: TrafficNetwork,
    prev_flow: np.ndarray,
    mode: str,
) -> TrafficNetwork:
    """Return a shallow copy of *network* with modified BPR parameters.

    The modification reflects congestion carried over from the previous period.
    """
    net = copy.copy(network)
    bpr_factor = 1.0 + network.bpr_alpha * (
        prev_flow / (network.capacity + 1e-10)
    ) ** network.bpr_beta

    if mode == "t0_scale":
        # Effective free-flow time = t0 * BPR(x_{t-1}) — captures residual congestion
        net.free_flow_time = network.free_flow_time * bpr_factor
    elif mode == "cap_scale":
        # Effective capacity reduced by congestion factor from previous period
        net.capacity = network.capacity / np.sqrt(np.clip(bpr_factor, 1.0, None))
    else:
        raise ValueError(f"Unknown feedback_mode: {mode!r}")

    return net

"""Physics-informed loss terms."""

from __future__ import annotations

import numpy as np
import torch


def node_supply(od_matrix: np.ndarray) -> np.ndarray:
    """Net outflow per node: production - attraction."""
    return od_matrix.sum(axis=1) - od_matrix.sum(axis=0)


def conservation_residual(
    flow: torch.Tensor,
    od_batch: torch.Tensor,
    incidence_out: torch.Tensor,
    incidence_in: torch.Tensor,
    od_to_supply_fn,
) -> torch.Tensor:
    """
    Simplified: use precomputed supply from flattened OD is hard;
    training uses precomputed supply vectors in batch.
    """
    raise NotImplementedError


def conservation_loss(
    flow: torch.Tensor,
    supply: torch.Tensor,
    incidence_out: torch.Tensor,
    incidence_in: torch.Tensor,
) -> torch.Tensor:
    """||B_out @ f - B_in @ f - s||^2  =>  (B_net @ f - s)^2 with B_net = out - in."""
    net_flow = incidence_out @ flow.T - incidence_in @ flow.T  # (n_nodes, batch)
    res = net_flow - supply.T
    return torch.mean(res**2)

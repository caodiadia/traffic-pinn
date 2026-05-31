"""MLP surrogate: OD vector -> link flows."""

from __future__ import annotations

import torch
import torch.nn as nn


class FlowSurrogate(nn.Module):
    def __init__(
        self,
        od_dim: int,
        n_links: int,
        hidden: int = 256,
        depth: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = od_dim
        for _ in range(depth):
            layers.append(nn.Linear(in_dim, hidden))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden
        layers.append(nn.Linear(in_dim, n_links))
        self.net = nn.Sequential(*layers)

    def forward(self, od: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.net(od))

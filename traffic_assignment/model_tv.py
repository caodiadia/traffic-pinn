"""Time-varying flow surrogate (B1 and B2 variants)."""

from __future__ import annotations

import torch
import torch.nn as nn


class FlowSurrogateTV(nn.Module):
    """B1 model: per-period input is the OD vector only.

    A shared MLP encoder is applied independently to each time period.
    Input normalisation is stored as non-trainable parameters set from
    the training-set statistics before training begins.

    Forward:
        od : (B, T, od_dim)  → output : (B, T, n_links)
        od : (B, od_dim)     → output : (B, n_links)   [single-period]
    """

    def __init__(
        self,
        od_dim: int,
        n_links: int,
        hidden: int = 256,
        depth: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        in_d = od_dim
        for _ in range(depth):
            layers.extend([nn.Linear(in_d, hidden), nn.LayerNorm(hidden), nn.ReLU()])
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_d = hidden
        layers.append(nn.Linear(in_d, n_links))
        self.net = nn.Sequential(*layers)

        # Learnable=False; set via set_normalization() before training
        self.register_buffer("od_mean", torch.zeros(od_dim))
        self.register_buffer("od_std", torch.ones(od_dim))

    def forward(self, od: torch.Tensor) -> torch.Tensor:
        batched_time = od.dim() == 3
        if batched_time:
            B, T, D = od.shape
            od_flat = od.reshape(B * T, D)
        else:
            od_flat = od

        od_norm = (od_flat - self.od_mean) / (self.od_std + 1e-8)
        out = torch.relu(self.net(od_norm))

        if batched_time:
            out = out.reshape(B, T, -1)
        return out

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.od_mean.copy_(mean)
        self.od_std.copy_(std.clamp(min=1e-8))


class FlowSurrogateTVB2(nn.Module):
    """B2 model: per-period input = [OD vector | normalised link impedance ratio].

    The impedance ratio phi_a = t_a_eff / t_a_0 encodes the cross-period BPR
    feedback explicitly so the network can exploit congestion state.

    Forward:
        od   : (B, T, od_dim)
        phi  : (B, T, n_links)   impedance ratio tilde_t / t0
        → output : (B, T, n_links)
    """

    def __init__(
        self,
        od_dim: int,
        n_links: int,
        hidden: int = 256,
        depth: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        in_d = od_dim + n_links  # concatenate OD + impedance ratio
        layers: list[nn.Module] = []
        for _ in range(depth):
            layers.extend([nn.Linear(in_d, hidden), nn.LayerNorm(hidden), nn.ReLU()])
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_d = hidden
        layers.append(nn.Linear(in_d, n_links))
        self.net = nn.Sequential(*layers)

        self.register_buffer("od_mean", torch.zeros(od_dim))
        self.register_buffer("od_std", torch.ones(od_dim))

    def forward(self, od: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        batched_time = od.dim() == 3
        if batched_time:
            B, T, D = od.shape
            od_flat = od.reshape(B * T, D)
            phi_flat = phi.reshape(B * T, -1)
        else:
            od_flat = od
            phi_flat = phi

        od_norm = (od_flat - self.od_mean) / (self.od_std + 1e-8)
        x = torch.cat([od_norm, phi_flat], dim=-1)
        out = torch.relu(self.net(x))

        if batched_time:
            out = out.reshape(B, T, -1)
        return out

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.od_mean.copy_(mean)
        self.od_std.copy_(std.clamp(min=1e-8))

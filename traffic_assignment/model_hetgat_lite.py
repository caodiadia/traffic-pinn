"""Small dependency-free graph-attention baseline inspired by HetGAT.

This is not a full reproduction of Liu and Meidani's HetGAT.  It is a
lightweight static UE baseline that uses OD-derived node features, directed
physical-road attention, and a link decoder.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DirectedGraphAttention(nn.Module):
    def __init__(self, hidden: int, edge_dim: int):
        super().__init__()
        self.msg = nn.Linear(hidden + edge_dim, hidden)
        self.att = nn.Linear(hidden * 2 + edge_dim, 1)
        self.self_loop = nn.Linear(hidden, hidden)

    def forward(
        self,
        h: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        # h: (B, N, H), edge_attr: (E, edge_dim)
        B, N, H = h.shape
        out = self.self_loop(h)
        h_src = h[:, src, :]
        h_dst = h[:, dst, :]
        eattr = edge_attr.unsqueeze(0).expand(B, -1, -1)
        msg = self.msg(torch.cat([h_src, eattr], dim=-1))
        score = F.leaky_relu(self.att(torch.cat([h_src, h_dst, eattr], dim=-1)).squeeze(-1))
        for node in range(N):
            mask = dst == node
            if torch.any(mask):
                weights = torch.softmax(score[:, mask], dim=1).unsqueeze(-1)
                out[:, node, :] = out[:, node, :] + torch.sum(weights * msg[:, mask, :], dim=1)
        return F.relu(out)


class HetGATLiteStatic(nn.Module):
    def __init__(
        self,
        n_zones: int,
        n_links: int,
        link_init_node,
        link_term_node,
        capacity,
        free_flow_time,
        hidden: int = 128,
        n_layers: int = 2,
    ):
        super().__init__()
        self.n_zones = n_zones
        self.n_links = n_links
        tri = torch.triu_indices(n_zones, n_zones)
        self.register_buffer("tri_i", tri[0])
        self.register_buffer("tri_j", tri[1])
        self.register_buffer("link_u", torch.as_tensor(link_init_node, dtype=torch.long))
        self.register_buffer("link_v", torch.as_tensor(link_term_node, dtype=torch.long))

        src = torch.cat([self.link_u, self.link_v, torch.arange(n_zones)])
        dst = torch.cat([self.link_v, self.link_u, torch.arange(n_zones)])
        cap = torch.as_tensor(capacity, dtype=torch.float32)
        fft = torch.as_tensor(free_flow_time, dtype=torch.float32)
        edge_attr = torch.stack(
            [
                torch.cat([cap / cap.mean(), cap / cap.mean(), torch.ones(n_zones)]),
                torch.cat([fft / fft.mean(), fft / fft.mean(), torch.ones(n_zones)]),
            ],
            dim=1,
        )
        self.register_buffer("src", src.long())
        self.register_buffer("dst", dst.long())
        self.register_buffer("edge_attr", edge_attr)

        link_attr = torch.stack([cap / cap.mean(), fft / fft.mean()], dim=1)
        self.register_buffer("link_attr", link_attr)

        self.node_in = nn.Linear(4, hidden)
        self.node_embed = nn.Embedding(n_zones, hidden)
        self.layers = nn.ModuleList(
            [DirectedGraphAttention(hidden, edge_dim=2) for _ in range(n_layers)]
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden * 2 + 3, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def od_to_node_features(self, od_vec: torch.Tensor) -> torch.Tensor:
        B = od_vec.shape[0]
        od = od_vec.new_zeros((B, self.n_zones, self.n_zones))
        od[:, self.tri_i, self.tri_j] = od_vec
        out_d = od.sum(dim=2)
        in_d = od.sum(dim=1)
        total = od.sum(dim=(1, 2), keepdim=False).unsqueeze(1).clamp_min(1e-6)
        out_n = out_d / total
        in_n = in_d / total
        bal_n = (out_d - in_d) / total
        total_node = (out_d + in_d) / total
        return torch.stack([out_n, in_n, bal_n, total_node], dim=-1)

    def forward(self, od_vec: torch.Tensor) -> torch.Tensor:
        B = od_vec.shape[0]
        node_feat = self.od_to_node_features(od_vec)
        node_ids = torch.arange(self.n_zones, device=od_vec.device)
        h = F.relu(self.node_in(node_feat) + self.node_embed(node_ids).unsqueeze(0))
        for layer in self.layers:
            h = layer(h, self.src, self.dst, self.edge_attr)
        hu = h[:, self.link_u, :]
        hv = h[:, self.link_v, :]
        total = od_vec.sum(dim=1, keepdim=True).unsqueeze(-1).expand(B, self.n_links, 1)
        link_attr = self.link_attr.unsqueeze(0).expand(B, -1, -1)
        y = self.decoder(torch.cat([hu, hv, link_attr, total / total.mean().clamp_min(1e-6)], dim=-1))
        return torch.relu(y.squeeze(-1))

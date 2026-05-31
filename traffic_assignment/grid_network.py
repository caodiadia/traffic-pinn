"""n x n grid network generator for scalability experiments."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .network import TrafficNetwork, _build_incidence


def build_grid_network(
    n: int,
    *,
    total_demand_scale: float = 1000.0,
    capacity: float = 1000.0,
    free_flow_time: float = 1.0,
    bpr_alpha: float = 0.15,
    bpr_beta: float = 4.0,
    seed: int = 42,
) -> TrafficNetwork:
    """
    Build directed grid: each cell connects east and south (if exists).
    Nodes indexed row-major: id = r * n + c.
    """
    n_nodes = n * n
    init_list, term_list = [], []

    def node_id(r: int, c: int) -> int:
        return r * n + c

    for r in range(n):
        for c in range(n):
            u = node_id(r, c)
            if c + 1 < n:
                init_list.append(u)
                term_list.append(node_id(r, c + 1))
            if r + 1 < n:
                init_list.append(u)
                term_list.append(node_id(r + 1, c))

    init_n = np.array(init_list, dtype=np.int64)
    term_n = np.array(term_list, dtype=np.int64)
    n_links = len(init_n)
    cap = np.full(n_links, capacity, dtype=np.float64)
    length = np.ones(n_links, dtype=np.float64)
    fft = np.full(n_links, free_flow_time, dtype=np.float64)
    out_inc, in_inc = _build_incidence(n_nodes, init_n, term_n)

    rng = np.random.default_rng(seed)
    od = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    # corner-to-corner + scattered pairs
    o = node_id(0, 0)
    d = node_id(n - 1, n - 1)
    od[o, d] = total_demand_scale * n
    for _ in range(max(3, n)):
        i, j = rng.integers(0, n_nodes, size=2)
        if i != j:
            od[i, j] += total_demand_scale * 0.1

    return TrafficNetwork(
        name=f"Grid_{n}x{n}",
        n_nodes=n_nodes,
        n_links=n_links,
        n_zones=n_nodes,
        link_init_node=init_n,
        link_term_node=term_n,
        link_tail=init_n.copy(),
        capacity=cap,
        length=length,
        free_flow_time=fft,
        bpr_alpha=bpr_alpha,
        bpr_beta=bpr_beta,
        base_od=od,
        incidence_out=out_inc,
        incidence_in=in_inc,
    )


def save_grid_bundle(net: TrafficNetwork, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    net.save_npz(out_dir / "network.npz")

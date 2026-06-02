"""All-or-nothing assignment via Dijkstra on link travel times."""

from __future__ import annotations

import heapq
from typing import List, Tuple

import numpy as np


def dijkstra(
    n_nodes: int,
    adj: List[List[Tuple[int, int, float]]],
    origin: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    adj[u] = list of (v, link_index, cost).
    Returns dist, pred_link (predecessor link index, -1 at origin).
    """
    dist = np.full(n_nodes, np.inf)
    pred_link = np.full(n_nodes, -1, dtype=np.int64)
    dist[origin] = 0.0
    heap: List[Tuple[float, int]] = [(0.0, origin)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v, link_idx, cost in adj[u]:
            nd = d + cost
            if nd < dist[v]:
                dist[v] = nd
                pred_link[v] = link_idx
                heapq.heappush(heap, (nd, v))
    return dist, pred_link


def trace_path(pred_link: np.ndarray, destination: int) -> List[int]:
    """Return link indices from origin to destination."""
    path: List[int] = []
    node = destination
    while pred_link[node] >= 0:
        link_idx = int(pred_link[node])
        path.append(link_idx)
        # recover tail node from link — caller passes tail array
        node = -1  # placeholder, fixed in aon_assignment
    return path


def all_or_nothing(
    network,
    link_times: np.ndarray,
    od_matrix: np.ndarray,
) -> np.ndarray:
    """Assign all demand on shortest paths; return link flows.

    Runs Dijkstra once per *origin* (not once per OD pair) for O(|origins|)
    shortest-path solves instead of the naive O(|OD pairs|) approach.
    """
    n_nodes = network.n_nodes
    n_links = network.n_links
    adj = network.build_adjacency(link_times)
    flow = np.zeros(n_links, dtype=np.float64)

    active_origins = np.where(od_matrix.sum(axis=1) > 0)[0]
    for o in active_origins:
        _, pred_link = dijkstra(n_nodes, adj, int(o))
        for d in np.where(od_matrix[o] > 0)[0]:
            demand = od_matrix[o, d]
            node = int(d)
            while pred_link[node] >= 0:
                link_idx = int(pred_link[node])
                flow[link_idx] += demand
                node = int(network.link_tail[link_idx])
    return flow

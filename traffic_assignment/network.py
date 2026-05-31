"""Traffic network container and TNTP Sioux Falls loader."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import requests

SIoux_FALLS_NET_URL = (
    "https://raw.githubusercontent.com/bstabler/TransportationNetworks/"
    "master/SiouxFalls/SiouxFalls_net.tntp"
)
SIoux_FALLS_OD_URL = (
    "https://raw.githubusercontent.com/bstabler/TransportationNetworks/"
    "master/SiouxFalls/SiouxFalls_trips.tntp"
)


@dataclass
class TrafficNetwork:
    name: str
    n_nodes: int
    n_links: int
    n_zones: int
    link_init_node: np.ndarray  # 0-based
    link_term_node: np.ndarray
    link_tail: np.ndarray  # tail node per directed link (for path trace)
    capacity: np.ndarray
    length: np.ndarray
    free_flow_time: np.ndarray
    bpr_alpha: float
    bpr_beta: float
    base_od: np.ndarray  # (n_zones, n_zones)
    incidence_out: np.ndarray  # (n_nodes, n_links) +1 leaving
    incidence_in: np.ndarray  # (n_nodes, n_links) +1 entering

    def build_adjacency(self, link_times: np.ndarray) -> List[List[Tuple[int, int, float]]]:
        adj: List[List[Tuple[int, int, float]]] = [[] for _ in range(self.n_nodes)]
        for a in range(self.n_links):
            u = int(self.link_init_node[a])
            v = int(self.link_term_node[a])
            adj[u].append((v, a, float(link_times[a])))
        return adj

    def save_npz(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            name=self.name,
            n_nodes=self.n_nodes,
            n_links=self.n_links,
            n_zones=self.n_zones,
            link_init_node=self.link_init_node,
            link_term_node=self.link_term_node,
            link_tail=self.link_tail,
            capacity=self.capacity,
            length=self.length,
            free_flow_time=self.free_flow_time,
            bpr_alpha=np.array(self.bpr_alpha),
            bpr_beta=np.array(self.bpr_beta),
            base_od=self.base_od,
            incidence_out=self.incidence_out,
            incidence_in=self.incidence_in,
        )

    @classmethod
    def load_npz(cls, path: Path) -> "TrafficNetwork":
        data = np.load(path, allow_pickle=True)
        return cls(
            name=str(data["name"]),
            n_nodes=int(data["n_nodes"]),
            n_links=int(data["n_links"]),
            n_zones=int(data["n_zones"]),
            link_init_node=data["link_init_node"],
            link_term_node=data["link_term_node"],
            link_tail=data["link_tail"],
            capacity=data["capacity"],
            length=data["length"],
            free_flow_time=data["free_flow_time"],
            bpr_alpha=float(data["bpr_alpha"]),
            bpr_beta=float(data["bpr_beta"]),
            base_od=data["base_od"],
            incidence_out=data["incidence_out"],
            incidence_in=data["incidence_in"],
        )


def _build_incidence(n_nodes: int, init_node: np.ndarray, term_node: np.ndarray):
    n_links = len(init_node)
    out_inc = np.zeros((n_nodes, n_links))
    in_inc = np.zeros((n_nodes, n_links))
    for a in range(n_links):
        out_inc[int(init_node[a]), a] = 1.0
        in_inc[int(term_node[a]), a] = 1.0
    return out_inc, in_inc


def parse_tntp_net(text: str) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_nodes, n_links = 0, 0
    init_n, term_n, cap, length, fft = [], [], [], [], []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        # Parse metadata tags
        m = re.match(r"<NUMBER OF NODES>\s+(\d+)", ln, re.I)
        if m:
            n_nodes = int(m.group(1))
            continue
        m = re.match(r"<NUMBER OF LINKS>\s+(\d+)", ln, re.I)
        if m:
            n_links = int(m.group(1))
            continue
        if ln.startswith("~") or ln.startswith("<") or ln.startswith(";"):
            continue
        # TNTP may use tabs or semicolons between fields
        tokens = [t for t in re.split(r"[\s;]+", ln) if t]
        if len(tokens) < 5:
            continue
        try:
            init_n.append(int(tokens[0]) - 1)
            term_n.append(int(tokens[1]) - 1)
            cap.append(float(tokens[2]))
            length.append(float(tokens[3]))
            fft.append(float(tokens[4]))
        except ValueError:
            continue

    return (
        n_nodes,
        np.array(init_n, dtype=np.int64),
        np.array(term_n, dtype=np.int64),
        np.array(cap, dtype=np.float64),
        np.array(length, dtype=np.float64),
        np.array(fft, dtype=np.float64),
    )


def parse_tntp_od(text: str, n_zones: int) -> np.ndarray:
    od = np.zeros((n_zones, n_zones), dtype=np.float64)
    current_origin = None
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("~"):
            continue
        if ln.startswith("Origin"):
            current_origin = int(ln.split()[-1]) - 1
            continue
        if current_origin is None:
            continue
        for dest_s, demand_s in re.findall(r"(\d+)\s*:\s*([\d.eE+-]+)", ln):
            dest = int(dest_s) - 1
            demand = float(demand_s)
            if 0 <= current_origin < n_zones and 0 <= dest < n_zones:
                od[current_origin, dest] += demand
    return od


def load_sioux_falls(data_dir: Path, download: bool = True) -> TrafficNetwork:
    data_dir = Path(data_dir)
    cache = data_dir / "network.npz"
    if cache.exists():
        return TrafficNetwork.load_npz(cache)

    net_path = data_dir / "SiouxFalls_net.tntp"
    od_path = data_dir / "SiouxFalls_trips.tntp"
    if download and (not net_path.exists() or not od_path.exists()):
        data_dir.mkdir(parents=True, exist_ok=True)
        net_path.write_text(requests.get(SIoux_FALLS_NET_URL, timeout=60).text, encoding="utf-8")
        od_path.write_text(requests.get(SIoux_FALLS_OD_URL, timeout=60).text, encoding="utf-8")

    n_nodes, init_n, term_n, cap, length, fft = parse_tntp_net(net_path.read_text(encoding="utf-8"))
    od = parse_tntp_od(od_path.read_text(encoding="utf-8"), n_zones=n_nodes)
    out_inc, in_inc = _build_incidence(n_nodes, init_n, term_n)

    net = TrafficNetwork(
        name="SiouxFalls",
        n_nodes=n_nodes,
        n_links=len(init_n),
        n_zones=n_nodes,
        link_init_node=init_n,
        link_term_node=term_n,
        link_tail=init_n.copy(),
        capacity=cap,
        length=length,
        free_flow_time=fft,
        bpr_alpha=0.15,
        bpr_beta=4.0,
        base_od=od,
        incidence_out=out_inc,
        incidence_in=in_inc,
    )
    net.save_npz(cache)
    return net

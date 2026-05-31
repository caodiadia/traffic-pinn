#!/usr/bin/env python3
"""Evaluate surrogate vs FW: MAPE, rel_gap proxy, inference time."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from traffic_assignment.bpr import link_travel_time
from traffic_assignment.dataset import load_split, od_to_vector, vector_to_od
from traffic_assignment.fw import relative_gap, solve_ue
from traffic_assignment.model import FlowSurrogate
from traffic_assignment.network import TrafficNetwork
from traffic_assignment.shortest_path import all_or_nothing


def mape(pred: np.ndarray, target: np.ndarray, eps: float = 1.0) -> float:
    return float(np.mean(np.abs(pred - target) / (np.abs(target) + eps)) * 100.0)


def surrogate_rel_gap(network, flow: np.ndarray, od_matrix: np.ndarray) -> float:
    """Evaluate gap using predicted flow as current solution."""
    lt = link_travel_time(
        flow, network.free_flow_time, network.capacity, network.bpr_alpha, network.bpr_beta
    )
    aux = all_or_nothing(network, lt, od_matrix)
    return relative_gap(flow, aux, lt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "sioux_falls")
    parser.add_argument("--model", type=Path, default=ROOT / "outputs" / "sioux_falls" / "best_model.pt")
    parser.add_argument("--n-fw-check", type=int, default=10, help="FW compare on subset")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "sioux_falls")
    args = parser.parse_args()

    net = TrafficNetwork.load_npz(args.data_dir / "network.npz")
    test_od, test_flow = load_split(args.data_dir / "test.npz")
    ckpt = torch.load(args.model, map_location=args.device, weights_only=False)

    model = FlowSurrogate(
        ckpt["od_dim"], ckpt["n_links"], hidden=ckpt["hidden"]
    ).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    n = len(test_od)
    preds = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(n):
            od_t = torch.tensor(test_od[i : i + 1], dtype=torch.float32, device=args.device)
            preds.append(model(od_t).cpu().numpy()[0])
    infer_total = time.perf_counter() - t0
    preds = np.stack(preds, axis=0)

    mapes = [mape(preds[i], test_flow[i]) for i in range(n)]
    gaps = []
    n_zones = net.n_zones
    tri = np.triu_indices(n_zones)
    for i in range(n):
        od = np.zeros((n_zones, n_zones))
        od[tri] = test_od[i]
        gaps.append(surrogate_rel_gap(net, preds[i], od))

    # FW timing on subset
    fw_times, fw_gaps = [], []
    for i in range(min(args.n_fw_check, n)):
        od = np.zeros((n_zones, n_zones))
        od[tri] = test_od[i]
        res = solve_ue(net, od, max_iter=500, target_gap=1e-4)
        fw_times.append(res.wall_time)
        fw_gaps.append(res.rel_gap)

    report = {
        "n_test": n,
        "mape_mean_pct": float(np.mean(mapes)),
        "mape_std_pct": float(np.std(mapes)),
        "surrogate_rel_gap_mean": float(np.mean(gaps)),
        "infer_ms_per_sample": infer_total / n * 1000.0,
        "fw_mean_s": float(np.mean(fw_times)) if fw_times else None,
        "fw_mean_rel_gap": float(np.mean(fw_gaps)) if fw_gaps else None,
        "speedup_vs_fw": (float(np.mean(fw_times)) / (infer_total / n)) if fw_times else None,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / "eval_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== Evaluation Report ===")
    for k, v in report.items():
        print(f"  {k}: {v}")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()

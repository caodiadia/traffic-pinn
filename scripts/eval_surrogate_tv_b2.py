#!/usr/bin/env python3
"""Evaluate B2 time-varying surrogate with autoregressive impedance feedback."""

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
from traffic_assignment.diagnostics import (
    bpr_impedance_ratio,
    node_conservation_metrics,
    supplies_from_od_matrices,
)
from traffic_assignment.fw import relative_gap
from traffic_assignment.model_tv import FlowSurrogateTVB2
from traffic_assignment.network import TrafficNetwork
from traffic_assignment.sequential_ue import sequential_ue
from traffic_assignment.shortest_path import all_or_nothing
from traffic_assignment.time_varying_od import generate_tv_od, reconstruct_tv_od_split


def mape(pred: np.ndarray, target: np.ndarray, eps: float = 1.0) -> float:
    return float(np.mean(np.abs(pred - target) / (np.abs(target) + eps)) * 100.0)


def infer_b2_sequence(
    model,
    network: TrafficNetwork,
    od_t: np.ndarray,
    period_means: np.ndarray,
    device: str,
) -> np.ndarray:
    """Infer one scenario period by period using predicted flow feedback.

    Period 1 uses phi=1. For later periods, phi is computed from the previous
    predicted denormalised flow via the same BPR impedance ratio used in B2
    training.
    """
    T = od_t.shape[0]
    n_links = len(period_means) and int(network.capacity.shape[0])
    preds = np.zeros((T, n_links), dtype=np.float32)
    phi = np.ones(n_links, dtype=np.float32)

    with torch.no_grad():
        for t in range(T):
            od_b = torch.tensor(od_t[t : t + 1], dtype=torch.float32, device=device)
            phi_b = torch.tensor(phi[None, :], dtype=torch.float32, device=device)
            pred_norm = model(od_b, phi_b).detach().cpu().numpy()[0]
            preds[t] = pred_norm * float(period_means[t])
            phi = bpr_impedance_ratio(network, preds[t]).astype(np.float32)

    return preds


def surrogate_rel_gap_tv(network, flows_t: np.ndarray, od_matrix: np.ndarray) -> float:
    gaps = []
    n_zones = network.n_zones
    tri = np.triu_indices(n_zones)
    for t in range(flows_t.shape[0]):
        od = np.zeros((n_zones, n_zones))
        od[tri] = od_matrix[t]
        lt = link_travel_time(
            flows_t[t],
            network.free_flow_time,
            network.capacity,
            network.bpr_alpha,
            network.bpr_beta,
        )
        aux = all_or_nothing(network, lt, od)
        gaps.append(relative_gap(flows_t[t], aux, lt))
    return float(np.mean(gaps))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "sioux_falls_tv")
    parser.add_argument("--net-dir", type=Path, default=ROOT / "data" / "sioux_falls")
    parser.add_argument("--model", type=Path, default=ROOT / "outputs" / "sioux_falls_tv_b2" / "best_model_tv_b2.pt")
    parser.add_argument("--n-fw-check", type=int, default=10)
    parser.add_argument("--dataset-seed", type=int, default=123)
    parser.add_argument("--n-train-source", type=int, default=100)
    parser.add_argument("--n-val-source", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "sioux_falls_tv_b2")
    args = parser.parse_args()

    net = TrafficNetwork.load_npz(args.net_dir / "network.npz")
    test_data = np.load(args.data_dir / "test.npz")
    test_od = test_data["od"]
    test_flow = test_data["flow"]

    ckpt = torch.load(args.model, map_location=args.device, weights_only=False)
    model = FlowSurrogateTVB2(ckpt["od_dim"], ckpt["n_links"]).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.set_normalization(
        torch.tensor(ckpt["od_mean"]),
        torch.tensor(ckpt["od_std"]),
    )
    model.eval()
    period_means = np.array(ckpt["period_means"], dtype=np.float32)

    N, T, _ = test_od.shape
    preds = []
    t0 = time.perf_counter()
    for i in range(N):
        preds.append(infer_b2_sequence(model, net, test_od[i], period_means, args.device))
    infer_total = time.perf_counter() - t0
    preds = np.stack(preds, axis=0)

    mapes_by_period = []
    wmapes_by_period = []
    for t in range(T):
        period_flow_mean = float(test_flow[:, t, :].mean())
        eps_t = max(1.0, period_flow_mean * 0.01)
        mapes_by_period.append(
            float(np.mean([mape(preds[i, t], test_flow[i, t], eps=eps_t) for i in range(N)]))
        )
        wmapes_by_period.append(
            float(
                np.sum(np.abs(preds[:, t, :] - test_flow[:, t, :]))
                / (np.sum(np.abs(test_flow[:, t, :])) + 1)
                * 100
            )
        )

    eps_all = max(1.0, float(test_flow.mean()) * 0.01)
    mape_overall = float(
        np.mean([mape(preds[i].ravel(), test_flow[i].ravel(), eps=eps_all) for i in range(N)])
    )
    wmape_overall = float(
        np.sum(np.abs(preds - test_flow)) / (np.sum(np.abs(test_flow)) + 1) * 100
    )
    gaps = [surrogate_rel_gap_tv(net, preds[i], test_od[i]) for i in range(N)]
    profile = np.load(args.data_dir / "profile.npy")
    full_test_od = reconstruct_tv_od_split(
        net.base_od,
        profile,
        "test",
        {
            "train": args.n_train_source,
            "val": args.n_val_source,
            "test": N,
        },
        seed=args.dataset_seed,
    )
    supplies = supplies_from_od_matrices(full_test_od)
    pred_cons = node_conservation_metrics(
        preds, supplies, net.incidence_out, net.incidence_in
    )
    label_cons = node_conservation_metrics(
        test_flow, supplies, net.incidence_out, net.incidence_in
    )

    fw_times = []
    rng = np.random.default_rng(99)
    for _ in range(min(args.n_fw_check, N)):
        od_tv = generate_tv_od(net.base_od, rng, T=T, profile=profile)
        t0 = time.perf_counter()
        sequential_ue(net, od_tv, K=1, target_gap=1e-3)
        fw_times.append(time.perf_counter() - t0)

    infer_ms = infer_total / N * 1000.0
    fw_mean = float(np.mean(fw_times)) if fw_times else None
    report = {
        "variant": "B2",
        "n_test": N,
        "T": T,
        "mape_overall_pct": mape_overall,
        "wmape_overall_pct": wmape_overall,
        "mape_by_period_pct": mapes_by_period,
        "wmape_by_period_pct": wmapes_by_period,
        "surrogate_rel_gap_mean": float(np.mean(gaps)),
        "conservation_pred": pred_cons,
        "conservation_label": label_cons,
        "infer_ms_per_scenario": infer_ms,
        "fw_sequential_mean_s": fw_mean,
        "speedup_vs_sequential_fw": (fw_mean / (infer_ms / 1000.0) if fw_mean else None),
        "feedback_input": "autoregressive_predicted_phi",
    }

    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / "eval_report_tv_b2.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== Time-Varying Surrogate Evaluation (B2) ===")
    for k, v in report.items():
        print(f"  {k}: {v}")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Evaluate time-varying PINN surrogate vs sequential FW benchmark."""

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
from traffic_assignment.dataset import od_to_vector
from traffic_assignment.diagnostics import node_conservation_metrics, supplies_from_od_matrices
from traffic_assignment.fw import relative_gap
from traffic_assignment.model_tv import FlowSurrogateTV
from traffic_assignment.network import TrafficNetwork
from traffic_assignment.sequential_ue import sequential_ue
from traffic_assignment.shortest_path import all_or_nothing
from traffic_assignment.time_varying_od import DEFAULT_PROFILE, generate_tv_od, reconstruct_tv_od_split


def mape(pred: np.ndarray, target: np.ndarray, eps: float = 1.0) -> float:
    return float(np.mean(np.abs(pred - target) / (np.abs(target) + eps)) * 100.0)


def surrogate_rel_gap_tv(network, flows_t: np.ndarray, od_matrix: np.ndarray) -> float:
    """Wardrop relative gap for a predicted T-period flow array."""
    gaps = []
    n_zones = network.n_zones
    tri = np.triu_indices(n_zones)
    for t in range(flows_t.shape[0]):
        od = np.zeros((n_zones, n_zones))
        od[tri] = od_matrix[t]
        lt = link_travel_time(
            flows_t[t], network.free_flow_time, network.capacity,
            network.bpr_alpha, network.bpr_beta,
        )
        aux = all_or_nothing(network, lt, od)
        gaps.append(relative_gap(flows_t[t], aux, lt))
    return float(np.mean(gaps))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "sioux_falls_tv")
    parser.add_argument("--net-dir", type=Path, default=ROOT / "data" / "sioux_falls")
    parser.add_argument("--model", type=Path, default=ROOT / "outputs" / "sioux_falls_tv" / "best_model_tv.pt")
    parser.add_argument("--n-fw-check", type=int, default=10)
    parser.add_argument("--dataset-seed", type=int, default=123)
    parser.add_argument("--n-train-source", type=int, default=100)
    parser.add_argument("--n-val-source", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "sioux_falls_tv")
    args = parser.parse_args()

    net = TrafficNetwork.load_npz(args.net_dir / "network.npz")
    test_data = np.load(args.data_dir / "test.npz")
    test_od = test_data["od"]      # (N, T, od_dim)
    test_flow = test_data["flow"]  # (N, T, n_links)

    ckpt = torch.load(args.model, map_location=args.device, weights_only=False)
    model = FlowSurrogateTV(
        ckpt["od_dim"], ckpt["n_links"],
        hidden=ckpt["hidden"], depth=ckpt["depth"],
    ).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.set_normalization(
        torch.tensor(ckpt["od_mean"]), torch.tensor(ckpt["od_std"])
    )
    model.eval()
    flow_scale = float(ckpt.get("flow_scale", 1.0))
    period_means = ckpt.get("period_means", None)  # list of T floats

    N, T, od_dim = test_od.shape
    n_links = test_flow.shape[-1]
    profile = np.load(args.data_dir / "profile.npy")

    # ── PINN inference ──────────────────────────────────────────────────────
    preds = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(N):
            od_t = torch.tensor(test_od[i : i + 1], dtype=torch.float32, device=args.device)
            pred_norm = model(od_t).cpu().numpy()[0]  # (T, n_links) normalised
            # De-normalise per period
            if period_means is not None:
                pred_denorm = np.zeros_like(pred_norm)
                for t_idx, pm in enumerate(period_means):
                    pred_denorm[t_idx] = pred_norm[t_idx] * pm
                preds.append(pred_denorm)
            else:
                preds.append(pred_norm * flow_scale)
    infer_total = time.perf_counter() - t0
    preds = np.stack(preds, axis=0)  # (N, T, n_links)

    # ── Per-period MAPE (eps = 1% of mean period flow for robustness) ────────
    mapes_by_period = []
    wmapes_by_period = []
    for t in range(T):
        period_flow_mean = float(test_flow[:, t, :].mean())
        eps_t = max(1.0, period_flow_mean * 0.01)
        m = float(np.mean([mape(preds[i, t], test_flow[i, t], eps=eps_t) for i in range(N)]))
        wm = float(np.sum(np.abs(preds[:, t, :] - test_flow[:, t, :])) /
                   (np.sum(np.abs(test_flow[:, t, :])) + 1) * 100)
        mapes_by_period.append(m)
        wmapes_by_period.append(wm)
    mean_flow_all = float(test_flow.mean())
    eps_all = max(1.0, mean_flow_all * 0.01)
    mape_overall = float(np.mean([
        mape(preds[i].ravel(), test_flow[i].ravel(), eps=eps_all) for i in range(N)
    ]))
    wmape_overall = float(
        np.sum(np.abs(preds - test_flow)) / (np.sum(np.abs(test_flow)) + 1) * 100
    )

    # ── Surrogate relative gap ───────────────────────────────────────────────
    gaps = [surrogate_rel_gap_tv(net, preds[i], test_od[i]) for i in range(N)]

    # ── Node conservation diagnostics ───────────────────────────────────────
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

    # ── Sequential FW timing on subset ──────────────────────────────────────
    fw_times = []
    rng = np.random.default_rng(99)
    for i in range(min(args.n_fw_check, N)):
        od_tv = generate_tv_od(net.base_od, rng, T=T, profile=profile)
        t0 = time.perf_counter()
        sequential_ue(net, od_tv, K=1, target_gap=1e-3)
        fw_times.append(time.perf_counter() - t0)

    report = {
        "n_test": N,
        "T": T,
        "mape_overall_pct": mape_overall,
        "wmape_overall_pct": wmape_overall,
        "mape_by_period_pct": mapes_by_period,
        "wmape_by_period_pct": wmapes_by_period,
        "surrogate_rel_gap_mean": float(np.mean(gaps)),
        "conservation_pred": pred_cons,
        "conservation_label": label_cons,
        "infer_ms_per_scenario": infer_total / N * 1000.0,
        "fw_sequential_mean_s": float(np.mean(fw_times)) if fw_times else None,
        "speedup_vs_sequential_fw": (
            float(np.mean(fw_times)) / (infer_total / N) if fw_times else None
        ),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / "eval_report_tv.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== Time-Varying Surrogate Evaluation ===")
    for k, v in report.items():
        print(f"  {k}: {v}")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()

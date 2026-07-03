#!/usr/bin/env python3
"""Train/evaluate a dependency-free HetGAT-inspired static baseline."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from traffic_assignment.dataset import load_split, vector_to_od
from traffic_assignment.diagnostics import node_conservation_metrics
from traffic_assignment.losses import conservation_loss, node_supply
from traffic_assignment.model_hetgat_lite import HetGATLiteStatic
from traffic_assignment.network import TrafficNetwork


def mape(pred: np.ndarray, target: np.ndarray, eps: float = 1.0) -> float:
    return float(np.mean(np.abs(pred - target) / (np.abs(target) + eps)) * 100.0)


def wmape(pred: np.ndarray, target: np.ndarray, eps: float = 1e-8) -> float:
    return float(np.sum(np.abs(pred - target)) / (np.sum(np.abs(target)) + eps) * 100.0)


def supplies_from_vecs(od_vecs: np.ndarray, n_zones: int) -> np.ndarray:
    return np.stack([node_supply(vector_to_od(v, n_zones)) for v in od_vecs], axis=0).astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "sioux_falls")
    p.add_argument("--epochs", type=int, default=250)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--lambda-cons", type=float, default=0.01)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "hetgat_lite_static")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    net = TrafficNetwork.load_npz(args.data_dir / "network.npz")
    train_od, train_flow = load_split(args.data_dir / "train.npz")
    val_od, val_flow = load_split(args.data_dir / "val.npz")
    test_od, test_flow = load_split(args.data_dir / "test.npz")

    flow_scale = float(train_flow.mean()) + 1e-8
    train_flow_n = train_flow / flow_scale
    val_flow_n = val_flow / flow_scale
    train_sup_n = supplies_from_vecs(train_od, net.n_zones) / flow_scale
    val_sup_n = supplies_from_vecs(val_od, net.n_zones) / flow_scale

    model = HetGATLiteStatic(
        net.n_zones,
        net.n_links,
        net.link_init_node,
        net.link_term_node,
        net.capacity,
        net.free_flow_time,
        hidden=args.hidden,
        n_layers=args.layers,
    ).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    mse = nn.MSELoss()
    inc_out = torch.tensor(net.incidence_out, dtype=torch.float32, device=args.device)
    inc_in = torch.tensor(net.incidence_in, dtype=torch.float32, device=args.device)

    train_ds = TensorDataset(
        torch.tensor(train_od, dtype=torch.float32),
        torch.tensor(train_flow_n, dtype=torch.float32),
        torch.tensor(train_sup_n, dtype=torch.float32),
    )
    val_ds = TensorDataset(
        torch.tensor(val_od, dtype=torch.float32),
        torch.tensor(val_flow_n, dtype=torch.float32),
        torch.tensor(val_sup_n, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    best_val = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr = 0.0
        for od_b, flow_b, sup_b in train_loader:
            od_b = od_b.to(args.device)
            flow_b = flow_b.to(args.device)
            sup_b = sup_b.to(args.device)
            pred = model(od_b)
            loss = mse(pred, flow_b)
            if args.lambda_cons > 0:
                loss = loss + args.lambda_cons * conservation_loss(pred, sup_b, inc_out, inc_in)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr += loss.item() * len(od_b)

        model.eval()
        va = 0.0
        with torch.no_grad():
            for od_b, flow_b, _ in val_loader:
                pred = model(od_b.to(args.device))
                va += mse(pred, flow_b.to(args.device)).item() * len(od_b)
        sched.step()
        tr /= len(train_ds)
        va /= len(val_ds)
        history.append({"epoch": epoch, "train": float(tr), "val": float(va)})
        if va < best_val:
            best_val = va
            torch.save(
                {
                    "model": model.state_dict(),
                    "flow_scale": flow_scale,
                    "hidden": args.hidden,
                    "layers": args.layers,
                },
                args.out / "best_model.pt",
            )
        if epoch == 1 or epoch % 25 == 0:
            print(f"epoch {epoch:3d} train={tr:.6f} val={va:.6f}")

    (args.out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    ckpt = torch.load(args.out / "best_model.pt", map_location=args.device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    preds = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(len(test_od)):
            od_b = torch.tensor(test_od[i:i + 1], dtype=torch.float32, device=args.device)
            preds.append((model(od_b).cpu().numpy()[0] * flow_scale).astype(np.float32))
    infer = (time.perf_counter() - t0) / len(test_od)
    preds = np.stack(preds, axis=0)
    supplies = supplies_from_vecs(test_od, net.n_zones)
    cons = node_conservation_metrics(preds, supplies, net.incidence_out, net.incidence_in)
    report = {
        "name": "HetGAT-lite static baseline (not full HetGAT reproduction)",
        "n_test": int(len(test_od)),
        "mape_mean_pct": float(np.mean([mape(preds[i], test_flow[i]) for i in range(len(test_od))])),
        "wmape_overall_pct": wmape(preds, test_flow),
        "infer_ms_per_sample": infer * 1000.0,
        "conservation_pred": cons,
        "best_val_mse": float(best_val),
    }
    (args.out / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== HetGAT-lite static baseline ===")
    for k, v in report.items():
        print(f"  {k}: {v}")
    print(f"Saved to {args.out / 'eval_report.json'}")


if __name__ == "__main__":
    main()

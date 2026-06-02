#!/usr/bin/env python3
"""Improved static surrogate training with input normalisation and cosine LR schedule."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from traffic_assignment.dataset import load_split
from traffic_assignment.losses import conservation_loss, node_supply
from traffic_assignment.model import FlowSurrogate
from traffic_assignment.network import TrafficNetwork


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "sioux_falls")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--lambda-cons", type=float, default=0.1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "sioux_falls_full")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    net = TrafficNetwork.load_npz(args.data_dir / "network.npz")

    train_od, train_flow = load_split(args.data_dir / "train.npz")
    val_od, val_flow = load_split(args.data_dir / "val.npz")

    # Input normalisation: z-score OD vectors
    od_mean = train_od.mean(axis=0).astype(np.float32)
    od_std = (train_od.std(axis=0) + 1e-8).astype(np.float32)
    train_od_norm = (train_od - od_mean) / od_std
    val_od_norm = (val_od - od_mean) / od_std

    # Flow normalisation (scale only — keep zero-mean for ReLU output)
    flow_scale = train_flow.mean() + 1e-8
    train_flow_norm = train_flow / flow_scale
    val_flow_norm = val_flow / flow_scale

    n_zones = net.n_zones
    tri = np.triu_indices(n_zones)

    def supplies_from_od_vec(vec: np.ndarray) -> np.ndarray:
        od = np.zeros((n_zones, n_zones))
        od[tri] = vec
        return node_supply(od)

    train_supply = np.stack([supplies_from_od_vec(v) for v in train_od], axis=0).astype(np.float32)
    val_supply = np.stack([supplies_from_od_vec(v) for v in val_od], axis=0).astype(np.float32)
    # Supply scaled the same as flow for conservation loss
    train_supply_norm = train_supply / flow_scale
    val_supply_norm = val_supply / flow_scale

    inc_out = torch.tensor(net.incidence_out, dtype=torch.float32)
    inc_in = torch.tensor(net.incidence_in, dtype=torch.float32)

    train_ds = TensorDataset(
        torch.tensor(train_od_norm),
        torch.tensor(train_flow_norm),
        torch.tensor(train_supply_norm),
    )
    val_ds = TensorDataset(
        torch.tensor(val_od_norm),
        torch.tensor(val_flow_norm),
        torch.tensor(val_supply_norm),
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    od_dim = train_od.shape[1]
    n_links = train_flow.shape[1]
    model = FlowSurrogate(od_dim, n_links, hidden=args.hidden, depth=args.depth).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    mse = nn.MSELoss()

    best_val = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for od_b, flow_b, sup_b in train_loader:
            od_b = od_b.to(args.device)
            flow_b = flow_b.to(args.device)
            sup_b = sup_b.to(args.device)
            pred = model(od_b)
            loss = mse(pred, flow_b)
            if args.lambda_cons > 0:
                loss = loss + args.lambda_cons * conservation_loss(
                    pred, sup_b, inc_out.to(args.device), inc_in.to(args.device)
                )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            train_loss += loss.item() * len(od_b)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for od_b, flow_b, sup_b in val_loader:
                od_b = od_b.to(args.device)
                flow_b = flow_b.to(args.device)
                pred = model(od_b)
                val_loss += mse(pred, flow_b).item() * len(od_b)

        scheduler.step()
        train_loss /= len(train_ds)
        val_loss /= len(val_ds)
        history.append({"epoch": epoch, "train": float(train_loss), "val": float(val_loss)})

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model": model.state_dict(),
                    "od_dim": od_dim,
                    "n_links": n_links,
                    "hidden": args.hidden,
                    "depth": args.depth,
                    "od_mean": od_mean,
                    "od_std": od_std,
                    "flow_scale": float(flow_scale),
                },
                args.out / "best_model.pt",
            )

        if epoch % 30 == 0 or epoch == 1:
            print(f"epoch {epoch:3d}  train={train_loss:.6f}  val={val_loss:.6f}")

    (args.out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Best val MSE (normalised): {best_val:.6f}")
    print(f"Saved model to {args.out / 'best_model.pt'}")


if __name__ == "__main__":
    main()

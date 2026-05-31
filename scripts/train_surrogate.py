#!/usr/bin/env python3
"""Train PINN-style flow surrogate on FW labels."""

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
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--lambda-cons", type=float, default=0.1, help="conservation loss weight")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "sioux_falls")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    net = TrafficNetwork.load_npz(args.data_dir / "network.npz")

    train_od, train_flow = load_split(args.data_dir / "train.npz")
    val_od, val_flow = load_split(args.data_dir / "val.npz")

    # Precompute node supply vectors for conservation loss.
    n_zones = net.n_zones
    tri = np.triu_indices(n_zones)

    def supplies_from_od_vec(vec: np.ndarray) -> np.ndarray:
        od = np.zeros((n_zones, n_zones))
        od[tri] = vec
        return node_supply(od)

    train_supply = np.stack([supplies_from_od_vec(v) for v in train_od], axis=0).astype(np.float32)
    val_supply = np.stack([supplies_from_od_vec(v) for v in val_od], axis=0).astype(np.float32)

    inc_out = torch.tensor(net.incidence_out, dtype=torch.float32)
    inc_in = torch.tensor(net.incidence_in, dtype=torch.float32)

    train_ds = TensorDataset(
        torch.tensor(train_od),
        torch.tensor(train_flow),
        torch.tensor(train_supply),
    )
    val_ds = TensorDataset(
        torch.tensor(val_od),
        torch.tensor(val_flow),
        torch.tensor(val_supply),
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    od_dim = train_od.shape[1]
    n_links = train_flow.shape[1]
    model = FlowSurrogate(od_dim, n_links, hidden=args.hidden).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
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

        train_loss /= len(train_ds)
        val_loss /= len(val_ds)
        history.append({"epoch": epoch, "train": train_loss, "val": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model": model.state_dict(),
                    "od_dim": od_dim,
                    "n_links": n_links,
                    "hidden": args.hidden,
                },
                args.out / "best_model.pt",
            )
        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch {epoch:3d}  train={train_loss:.6f}  val={val_loss:.6f}")

    (args.out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Best val MSE: {best_val:.6f}")
    print(f"Saved model to {args.out / 'best_model.pt'}")


if __name__ == "__main__":
    main()

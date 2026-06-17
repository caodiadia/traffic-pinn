#!/usr/bin/env python3
"""Train B2 time-varying surrogate: OD + impedance ratio phi per period."""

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

from traffic_assignment.diagnostics import phi_trajectory_from_flows
from traffic_assignment.diagnostics import supplies_from_od_matrices
from traffic_assignment.losses import conservation_loss
from traffic_assignment.model_tv import FlowSurrogateTVB2
from traffic_assignment.network import TrafficNetwork
from traffic_assignment.time_varying_od import reconstruct_tv_od_split


def build_phi_trajectories(net: TrafficNetwork, flows: np.ndarray) -> np.ndarray:
    """Build B2 impedance-ratio inputs for each scenario in a flow dataset."""
    return np.stack(
        [phi_trajectory_from_flows(net, flows[i]) for i in range(len(flows))],
        axis=0,
    ).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "sioux_falls_tv")
    parser.add_argument("--net-dir", type=Path, default=ROOT / "data" / "sioux_falls")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda-cons", type=float, default=0.1)
    parser.add_argument("--dataset-seed", type=int, default=123)
    parser.add_argument("--n-train-source", type=int, default=100)
    parser.add_argument("--n-val-source", type=int, default=20)
    parser.add_argument("--n-test-source", type=int, default=30)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "sioux_falls_tv_b2")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    net = TrafficNetwork.load_npz(args.net_dir / "network.npz")

    train_data = np.load(args.data_dir / "train.npz")
    val_data = np.load(args.data_dir / "val.npz")
    train_od = train_data["od"].astype(np.float32)
    train_flow = train_data["flow"].astype(np.float32)
    val_od = val_data["od"].astype(np.float32)
    val_flow = val_data["flow"].astype(np.float32)

    N, T, od_dim = train_od.shape
    n_links = train_flow.shape[-1]
    n_zones = net.n_zones
    # phi from label flows (teacher trajectory)
    train_phi = build_phi_trajectories(net, train_flow)
    val_phi = build_phi_trajectories(net, val_flow)

    period_means = train_flow.reshape(N, T, -1).mean(axis=(0, 2))
    train_flow_n = train_flow.copy()
    val_flow_n = val_flow.copy()
    for t in range(T):
        s = float(period_means[t]) + 1e-8
        train_flow_n[:, t, :] /= s
        val_flow_n[:, t, :] /= s

    od_flat = train_od.reshape(-1, od_dim)
    od_mean = torch.tensor(od_flat.mean(0), dtype=torch.float32)
    od_std = torch.tensor(od_flat.std(0) + 1e-8, dtype=torch.float32)

    profile = np.load(args.data_dir / "profile.npy")
    split_counts = {
        "train": args.n_train_source,
        "val": args.n_val_source,
        "test": args.n_test_source,
    }
    train_sup = supplies_from_od_matrices(
        reconstruct_tv_od_split(
            net.base_od, profile, "train", split_counts, seed=args.dataset_seed
        )
    ).astype(np.float32)
    val_sup = supplies_from_od_matrices(
        reconstruct_tv_od_split(
            net.base_od, profile, "val", split_counts, seed=args.dataset_seed
        )
    ).astype(np.float32)
    for t in range(T):
        s = float(period_means[t]) + 1e-8
        train_sup[:, t, :] /= s
        val_sup[:, t, :] /= s

    inc_out = torch.tensor(net.incidence_out, dtype=torch.float32)
    inc_in = torch.tensor(net.incidence_in, dtype=torch.float32)

    train_ds = TensorDataset(
        torch.tensor(train_od),
        torch.tensor(train_phi),
        torch.tensor(train_flow_n),
        torch.tensor(train_sup),
    )
    val_ds = TensorDataset(
        torch.tensor(val_od),
        torch.tensor(val_phi),
        torch.tensor(val_flow_n),
        torch.tensor(val_sup),
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    model = FlowSurrogateTVB2(od_dim, n_links).to(args.device)
    model.set_normalization(od_mean, od_std)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    mse = nn.MSELoss()
    best_val = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for od_b, phi_b, flow_b, sup_b in train_loader:
            od_b = od_b.to(args.device)
            phi_b = phi_b.to(args.device)
            flow_b = flow_b.to(args.device)
            sup_b = sup_b.to(args.device)
            pred = model(od_b, phi_b)
            loss = mse(pred, flow_b)
            if args.lambda_cons > 0:
                B2, T2, _ = pred.shape
                loss = loss + args.lambda_cons * conservation_loss(
                    pred.reshape(B2 * T2, -1),
                    sup_b.reshape(B2 * T2, -1),
                    inc_out.to(args.device),
                    inc_in.to(args.device),
                )
            opt.zero_grad()
            loss.backward()
            opt.step()
            train_loss += loss.item() * len(od_b)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for od_b, phi_b, flow_b, _ in val_loader:
                pred = model(od_b.to(args.device), phi_b.to(args.device))
                val_loss += mse(pred, flow_b.to(args.device)).item() * len(od_b)

        train_loss /= len(train_ds)
        val_loss /= len(val_ds)
        history.append({"epoch": epoch, "train": train_loss, "val": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model": model.state_dict(),
                    "variant": "B2",
                    "od_dim": od_dim,
                    "n_links": n_links,
                    "od_mean": od_mean.numpy(),
                    "od_std": od_std.numpy(),
                    "period_means": period_means.tolist(),
                },
                args.out / "best_model_tv_b2.pt",
            )
        if epoch % 20 == 0 or epoch == 1:
            print(f"epoch {epoch:3d}  train={train_loss:.6f}  val={val_loss:.6f}")

    (args.out / "history_tv_b2.json").write_text(json.dumps(history, indent=2))
    print(f"Best val MSE: {best_val:.6f}  -> {args.out / 'best_model_tv_b2.pt'}")


if __name__ == "__main__":
    main()

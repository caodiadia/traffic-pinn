#!/usr/bin/env python3
"""Train time-varying PINN flow surrogate (B1: per-period OD → link flows)."""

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

from traffic_assignment.diagnostics import supplies_from_od_matrices
from traffic_assignment.losses import conservation_loss
from traffic_assignment.model_tv import FlowSurrogateTV
from traffic_assignment.network import TrafficNetwork
from traffic_assignment.time_varying_od import reconstruct_tv_od_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "sioux_falls_tv")
    parser.add_argument("--net-dir", type=Path, default=ROOT / "data" / "sioux_falls")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--lambda-cons", type=float, default=0.1)
    parser.add_argument("--dataset-seed", type=int, default=123)
    parser.add_argument("--n-train-source", type=int, default=100)
    parser.add_argument("--n-val-source", type=int, default=20)
    parser.add_argument("--n-test-source", type=int, default=30)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "sioux_falls_tv")
    parser.add_argument(
        "--period-weights",
        type=str,
        default="",
        help="Comma-separated per-period loss weights, e.g. '1,1,1,1,3' to upweight T5. "
             "Empty = uniform.",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    net = TrafficNetwork.load_npz(args.net_dir / "network.npz")

    train_data = np.load(args.data_dir / "train.npz")
    val_data = np.load(args.data_dir / "val.npz")
    train_od = train_data["od"].astype(np.float32)    # (N, T, od_dim)
    train_flow = train_data["flow"].astype(np.float32)
    val_od = val_data["od"].astype(np.float32)
    val_flow = val_data["flow"].astype(np.float32)

    N, T, od_dim = train_od.shape
    n_links = train_flow.shape[-1]
    n_zones = net.n_zones
    print(f"Train: N={N} T={T} od_dim={od_dim} n_links={n_links}")

    # Per-period flow normalisation: each period scaled by its own mean
    # so the network predicts relative to per-period demand, not peak only.
    flow_scale_per_period = train_flow.reshape(-1, T, train_flow.shape[-1]).mean(axis=(0, 2), keepdims=True) + 1e-8
    # shape: (1, T, 1); broadcast to (N, T, n_links)
    flow_scale_per_period_np = train_flow.reshape(-1, T, train_flow.shape[-1]).mean(axis=0).mean(axis=-1)  # (T,)
    flow_scale = float(train_flow.mean()) + 1e-8  # global scale for checkpoint
    # Normalise by per-period mean across all links
    period_means = train_flow.reshape(N, T, -1).mean(axis=(0, 2))  # (T,)
    print(f"Per-period flow means: {period_means.round(0)}")
    train_flow_norm = np.zeros_like(train_flow)
    val_flow_norm = np.zeros_like(val_flow)
    for t in range(T):
        s = float(period_means[t]) + 1e-8
        train_flow_norm[:, t, :] = train_flow[:, t, :] / s
        val_flow_norm[:, t, :] = val_flow[:, t, :] / s
    train_flow = train_flow_norm.astype(np.float32)
    val_flow = val_flow_norm.astype(np.float32)
    print(f"Global flow scale reference: {flow_scale:.1f}")

    # Input normalisation from training data
    od_flat_np = train_od.reshape(-1, od_dim)
    od_mean = torch.tensor(od_flat_np.mean(0), dtype=torch.float32)
    od_std = torch.tensor(od_flat_np.std(0) + 1e-8, dtype=torch.float32)

    # Conservation-loss node supply vectors from the full OD matrices used by
    # the FW teacher. The saved OD arrays are compact upper-triangle vectors
    # and are not sufficient for physical conservation when base OD is directed.
    print("Precomputing full-OD supply vectors...")
    Nv = len(val_od)
    profile = np.load(args.data_dir / "profile.npy")
    split_counts = {
        "train": args.n_train_source,
        "val": args.n_val_source,
        "test": args.n_test_source,
    }
    raw_train_sup = supplies_from_od_matrices(
        reconstruct_tv_od_split(
            net.base_od, profile, "train", split_counts, seed=args.dataset_seed
        )
    )
    raw_val_sup = supplies_from_od_matrices(
        reconstruct_tv_od_split(
            net.base_od, profile, "val", split_counts, seed=args.dataset_seed
        )
    )
    assert raw_train_sup.shape == (N, T, n_zones)
    assert raw_val_sup.shape == (Nv, T, n_zones)
    train_sup = np.zeros_like(raw_train_sup, dtype=np.float32)
    val_sup = np.zeros_like(raw_val_sup, dtype=np.float32)
    for t in range(T):
        s = float(period_means[t]) + 1e-8
        train_sup[:, t, :] = raw_train_sup[:, t, :] / s
        val_sup[:, t, :] = raw_val_sup[:, t, :] / s

    inc_out = torch.tensor(net.incidence_out, dtype=torch.float32)
    inc_in = torch.tensor(net.incidence_in, dtype=torch.float32)

    train_ds = TensorDataset(
        torch.tensor(train_od), torch.tensor(train_flow), torch.tensor(train_sup)
    )
    val_ds = TensorDataset(
        torch.tensor(val_od), torch.tensor(val_flow), torch.tensor(val_sup)
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    # Per-period loss weights (normalised so mean == 1, preserving overall loss scale)
    if args.period_weights:
        pw = [float(x) for x in args.period_weights.split(",")]
        assert len(pw) == T, f"--period-weights must have {T} values, got {len(pw)}"
        pw_arr = np.array(pw, dtype=np.float32)
        pw_arr = pw_arr / pw_arr.mean()  # normalise: mean=1, scale unchanged
        period_w = torch.tensor(pw_arr, dtype=torch.float32).to(args.device)
        print(f"Period weights (normalised): {pw_arr.round(3).tolist()}")
    else:
        period_w = None

    model = FlowSurrogateTV(od_dim, n_links, hidden=args.hidden, depth=args.depth).to(args.device)
    model.set_normalization(od_mean, od_std)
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

            pred = model(od_b)  # (B, T, n_links)
            if period_w is not None:
                # Weighted per-period MSE: weight each period independently
                sq_err = (pred - flow_b) ** 2          # (B, T, n_links)
                loss_per_t = sq_err.mean(dim=(0, 2))   # (T,)
                loss = (loss_per_t * period_w).mean()
            else:
                loss = mse(pred, flow_b)

            if args.lambda_cons > 0:
                B2, T2, _ = pred.shape
                pred_flat = pred.reshape(B2 * T2, -1)
                sup_flat = sup_b.reshape(B2 * T2, -1)
                loss = loss + args.lambda_cons * conservation_loss(
                    pred_flat, sup_flat,
                    inc_out.to(args.device), inc_in.to(args.device),
                )

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            train_loss += loss.item() * len(od_b)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for od_b, flow_b, _ in val_loader:
                pred = model(od_b.to(args.device))
                val_loss += mse(pred, flow_b.to(args.device)).item() * len(od_b)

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
                    "od_mean": od_mean.numpy(),
                    "od_std": od_std.numpy(),
                    "flow_scale": flow_scale,
                    "period_means": period_means.tolist(),
                },
                args.out / "best_model_tv.pt",
            )

        if epoch % 20 == 0 or epoch == 1:
            print(f"epoch {epoch:3d}  train={train_loss:.6f}  val={val_loss:.6f}")

    (args.out / "history_tv.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Best val MSE: {best_val:.6f}")
    print(f"Saved model to {args.out / 'best_model_tv.pt'}")


if __name__ == "__main__":
    main()

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pooled_ridge import decode_mode, make_drivers


ROOT = Path(__file__).resolve().parents[1]
SEED = 2026
VAL_N = 2200


class DilatedTCN(nn.Module):
    def __init__(
        self,
        in_channels,
        channels=80,
        dilations=(1, 2, 4, 8, 16, 32, 64),
        dropout=0.05,
        block_convs=1,
        context_mode="causal",
        global_pool=False,
        thermal_head=False,
        thermal_only=False,
        thermal_states=1,
    ):
        super().__init__()
        self.input = nn.Conv1d(in_channels, channels, kernel_size=1)
        self.block_convs = block_convs
        self.context_mode = context_mode
        self.global_pool = global_pool
        self.thermal_head = thermal_head
        self.thermal_only = thermal_only
        self.thermal_states = thermal_states
        self.blocks = nn.ModuleList()
        self.dilations = dilations
        if block_convs == 1:
            for dilation in dilations:
                self.blocks.append(nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation))
            self.norms = nn.ModuleList([nn.GroupNorm(8, channels) for _ in dilations])
        else:
            self.deep_blocks = nn.ModuleList()
            self.norms = nn.ModuleList()
            for dilation in dilations:
                block = nn.ModuleList()
                norms = nn.ModuleList()
                for _ in range(block_convs):
                    block.append(nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation))
                    norms.append(nn.GroupNorm(8, channels))
                self.deep_blocks.append(block)
                self.norms.append(norms)
        self.dropout = nn.Dropout(dropout)
        if global_pool:
            self.global_branch = nn.Sequential(
                nn.Linear(channels * 2, channels),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(channels, channels),
            )
        self.head = nn.Sequential(
            nn.Conv1d(channels, 48, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(48, 1, kernel_size=1),
        )
        if thermal_head:
            self.thermal_equilibrium = nn.Conv1d(channels, thermal_states, kernel_size=1)
            self.thermal_decay = nn.Conv1d(channels, thermal_states, kernel_size=1)
            self.thermal_decay_bias = nn.Parameter(torch.linspace(-1.0, 2.5, thermal_states))
            if thermal_states > 1:
                self.thermal_output = nn.Linear(thermal_states, 1)
                nn.init.constant_(self.thermal_output.weight, 1.0 / thermal_states)
                nn.init.zeros_(self.thermal_output.bias)
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        h = F.gelu(self.input(x))
        if self.block_convs == 1:
            for conv, norm, dilation in zip(self.blocks, self.norms, self.dilations):
                # Strictly causal padding: output at t can use inputs at times <= t.
                if self.context_mode == "causal":
                    z = F.pad(h, (2 * dilation, 0))
                else:
                    z = F.pad(h, (dilation, dilation))
                z = conv(z)
                z = norm(z)
                z = self.dropout(F.gelu(z))
                h = h + z
        else:
            for convs, norms, dilation in zip(self.deep_blocks, self.norms, self.dilations):
                z = h
                for conv, norm in zip(convs, norms):
                    if self.context_mode == "causal":
                        z = F.pad(z, (2 * dilation, 0))
                    else:
                        z = F.pad(z, (dilation, dilation))
                    z = F.gelu(norm(conv(z)))
                    z = self.dropout(z)
                h = h + z
        if self.global_pool:
            pooled = torch.cat((h.mean(dim=-1), h.max(dim=-1).values), dim=-1)
            global_context = self.global_branch(pooled)
            h = h + F.gelu(global_context[:, :, None])
        local_prediction = self.head(h).squeeze(1)
        if self.thermal_head:
            equilibrium = self.thermal_equilibrium(h).transpose(1, 2)
            decay = torch.sigmoid(
                self.thermal_decay(h).transpose(1, 2) + self.thermal_decay_bias
            )
            state_history = [equilibrium[:, 0]]
            for t in range(1, h.shape[-1]):
                state_history.append(
                    decay[:, t] * state_history[-1]
                    + (1.0 - decay[:, t]) * equilibrium[:, t]
                )
            state = torch.stack(state_history, dim=1)
            if self.thermal_states > 1:
                state = self.thermal_output(state).squeeze(-1)
            else:
                state = state.squeeze(-1)
            if self.thermal_only:
                local_prediction = state
            else:
                local_prediction = local_prediction + state
        return local_prediction[..., 72:]


@torch.no_grad()
def evaluate(model, data, y_mean, y_std, truth=None, batch_size=256):
    model.eval()
    predictions = []
    for start in range(0, len(data), batch_size):
        pred = model(data[start : start + batch_size])
        predictions.append(pred.cpu())
    pred_np = torch.cat(predictions).numpy() * y_std + y_mean
    if truth is None:
        return pred_np
    mae = float(np.abs(pred_np - truth).mean())
    return pred_np, mae


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--channels", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--tag", type=str, default="tcn_direct")
    parser.add_argument("--init-checkpoint", type=str, default="")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--driver-variant", type=int, default=1)
    parser.add_argument("--block-convs", type=int, default=1)
    parser.add_argument("--context-mode", choices=["causal", "centered"], default="causal")
    parser.add_argument("--train-all", action="store_true")
    parser.add_argument("--reuse-norm", action="store_true")
    parser.add_argument("--diff-weight", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--global-pool", action="store_true")
    parser.add_argument("--thermal-head", action="store_true")
    parser.add_argument("--thermal-only", action="store_true")
    parser.add_argument("--thermal-states", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.train_all:
        train_idx = np.arange(13673)
        val_idx = np.array([], dtype=np.int64)
    else:
        rng = np.random.default_rng(SEED)
        val_idx = np.sort(rng.choice(13673, VAL_N, replace=False))
        train_mask = np.ones(13673, dtype=bool)
        train_mask[val_idx] = False
        train_idx = np.flatnonzero(train_mask)

    checkpoint = None
    if args.init_checkpoint:
        checkpoint = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)

    x = np.load(ROOT / "train_x.npy")
    y = np.load(ROOT / "train_y.npy")
    mode = decode_mode(x[..., 4])
    drivers = make_drivers(x, mode, args.driver_variant).astype(np.float32)
    if args.reuse_norm and checkpoint is not None:
        channel_mean = checkpoint["channel_mean"]
        channel_std = checkpoint["channel_std"]
    else:
        channel_mean = drivers[train_idx].mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
        channel_std = drivers[train_idx].std(axis=(0, 1), dtype=np.float64).astype(np.float32)
        channel_std = np.maximum(channel_std, 1e-6)
    drivers = (drivers - channel_mean) / channel_std
    if args.reuse_norm and checkpoint is not None:
        y_mean = float(checkpoint["y_mean"])
        y_std = float(checkpoint["y_std"])
    else:
        y_mean = float(y[train_idx].mean())
        y_std = float(y[train_idx].std())

    train_x = torch.from_numpy(drivers[train_idx].transpose(0, 2, 1).copy())
    val_x = torch.from_numpy(drivers[val_idx].transpose(0, 2, 1).copy()) if len(val_idx) else None
    train_y = torch.from_numpy(((y[train_idx] - y_mean) / y_std).astype(np.float32))
    val_y_np = y[val_idx]

    model = DilatedTCN(
        in_channels=drivers.shape[-1],
        channels=args.channels,
        block_convs=args.block_convs,
        context_mode=args.context_mode,
        dropout=args.dropout,
        global_pool=args.global_pool,
        thermal_head=args.thermal_head,
        thermal_only=args.thermal_only,
        thermal_states=args.thermal_states,
    )
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
        print(
            json.dumps(
                {
                    "initialized_from": args.init_checkpoint,
                    "previous_epoch": checkpoint["epoch"],
                    "previous_val_mae": checkpoint["val_mae"],
                }
            ),
            flush=True,
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
    loss_fn = nn.L1Loss()
    output_dir = ROOT / "work" / "models"
    output_dir.mkdir(exist_ok=True)
    best = float("inf")
    history = []
    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        order = torch.randperm(len(train_x))
        losses = []
        for batch_start in range(0, len(order), args.batch_size):
            ids = order[batch_start : batch_start + args.batch_size]
            xb = train_x[ids]
            yb = train_y[ids]
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            if args.diff_weight > 0:
                pred_diff = pred[:, 1:] - pred[:, :-1]
                target_diff = yb[:, 1:] - yb[:, :-1]
                loss = loss + args.diff_weight * loss_fn(pred_diff, target_diff)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        if val_x is not None:
            val_pred, val_mae = evaluate(model, val_x, y_mean, y_std, val_y_np)
        else:
            val_pred = None
            val_mae = float("nan")
        row = {
            "epoch": epoch,
            "train_l1_standardized": float(np.mean(losses)),
            "val_mae": val_mae,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": round(time.time() - t0, 2),
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if args.train_all or val_mae < best:
            best = val_mae
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "channels": args.channels,
                    "input_channels": int(drivers.shape[-1]),
                    "channel_mean": channel_mean,
                    "channel_std": channel_std,
                    "y_mean": y_mean,
                    "y_std": y_std,
                    "val_mae": best,
                    "epoch": epoch,
                    "seed": args.seed,
                    "architecture": "causal_dilated_tcn_one_conv_residual",
                    "block_convs": args.block_convs,
                    "context_mode": args.context_mode,
                    "driver_variant": args.driver_variant,
                    "dropout": args.dropout,
                    "global_pool": args.global_pool,
                    "thermal_head": args.thermal_head,
                    "thermal_only": args.thermal_only,
                    "thermal_states": args.thermal_states,
                },
                output_dir / f"{args.tag}_best.pt",
            )
            if val_pred is not None:
                np.save(output_dir / f"{args.tag}_val_prediction.npy", val_pred.astype(np.float32))
                np.save(output_dir / f"{args.tag}_val_idx.npy", val_idx)

    result = {
        "tag": args.tag,
        "seed": args.seed,
        "best_val_mae": best,
        "total_seconds": round(time.time() - start_time, 2),
        "history": history,
        "args": vars(args),
    }
    (output_dir / f"{args.tag}_history.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

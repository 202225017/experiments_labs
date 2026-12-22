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
SPLIT_SEED = 2026
VAL_N = 2200


class CausalConvTransformer(nn.Module):
    def __init__(
        self,
        input_channels,
        hidden_size=80,
        layers=3,
        heads=4,
        ff_size=192,
        dropout=0.05,
        conv_stem=True,
    ):
        super().__init__()
        self.projection = nn.Linear(input_channels, hidden_size)
        self.position = nn.Parameter(torch.zeros(1, 168, hidden_size))
        self.stem = (
            nn.Conv1d(hidden_size, hidden_size, kernel_size=3)
            if conv_stem
            else None
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=heads,
            dim_feedforward=ff_size,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 1),
        )
        mask = torch.triu(torch.ones(168, 168, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x):
        # x: [batch, time, channels]
        h = self.projection(x) + self.position
        if self.stem is not None:
            z = self.stem(F.pad(h.transpose(1, 2), (2, 0))).transpose(1, 2)
            h = h + F.gelu(z)
        h = self.encoder(h, mask=self.causal_mask)
        return self.head(self.norm(h[:, 72:, :])).squeeze(-1)


@torch.no_grad()
def evaluate(model, data, y_mean, y_std, truth=None, batch_size=256):
    model.eval()
    pred = torch.cat([model(data[i : i + batch_size]).cpu() for i in range(0, len(data), batch_size)])
    pred_np = pred.numpy() * y_std + y_mean
    if truth is None:
        return pred_np
    return pred_np, float(np.abs(pred_np - truth).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--hidden", type=int, default=80)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--ff-size", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.0015)
    parser.add_argument("--seed", type=int, default=8026)
    parser.add_argument("--tag", default="transformer_h80")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--no-conv-stem", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(SPLIT_SEED)
    val_idx = np.sort(rng.choice(13673, VAL_N, replace=False))
    train_mask = np.ones(13673, dtype=bool)
    train_mask[val_idx] = False
    train_idx = np.flatnonzero(train_mask)

    x = np.load(ROOT / "train_x.npy")
    y = np.load(ROOT / "train_y.npy")
    drivers = make_drivers(x, decode_mode(x[..., 4]), 1).astype(np.float32)
    mean = drivers[train_idx].mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = np.maximum(
        drivers[train_idx].std(axis=(0, 1), dtype=np.float64).astype(np.float32), 1e-6
    )
    drivers = (drivers - mean) / std
    y_mean = float(y[train_idx].mean())
    y_std = float(y[train_idx].std())

    train_x = torch.from_numpy(drivers[train_idx].copy())
    val_x = torch.from_numpy(drivers[val_idx].copy())
    train_y = torch.from_numpy(((y[train_idx] - y_mean) / y_std).astype(np.float32))
    val_y = y[val_idx]

    model = CausalConvTransformer(
        input_channels=drivers.shape[-1],
        hidden_size=args.hidden,
        layers=args.layers,
        heads=args.heads,
        ff_size=args.ff_size,
        dropout=args.dropout,
        conv_stem=not args.no_conv_stem,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.03
    )
    loss_fn = nn.L1Loss()
    output_dir = ROOT / "work" / "models"
    output_dir.mkdir(exist_ok=True)
    best = float("inf")
    history = []
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        order = torch.randperm(len(train_x))
        losses = []
        for start in range(0, len(order), args.batch_size):
            ids = order[start : start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            pred = model(train_x[ids])
            loss = loss_fn(pred, train_y[ids])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        val_pred, val_mae = evaluate(model, val_x, y_mean, y_std, val_y)
        row = {
            "epoch": epoch,
            "train_l1_standardized": float(np.mean(losses)),
            "val_mae": val_mae,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": round(time.time() - t0, 2),
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if val_mae < best:
            best = val_mae
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "hidden_size": args.hidden,
                    "layers": args.layers,
                    "heads": args.heads,
                    "ff_size": args.ff_size,
                    "dropout": args.dropout,
                    "conv_stem": not args.no_conv_stem,
                    "input_channels": int(drivers.shape[-1]),
                    "channel_mean": mean,
                    "channel_std": std,
                    "y_mean": y_mean,
                    "y_std": y_std,
                    "val_mae": best,
                    "epoch": epoch,
                    "seed": args.seed,
                    "architecture": "causal_conv_transformer",
                },
                output_dir / f"{args.tag}_best.pt",
            )
            np.save(output_dir / f"{args.tag}_val_prediction.npy", val_pred.astype(np.float32))
            np.save(output_dir / f"{args.tag}_val_idx.npy", val_idx)
    result = {
        "tag": args.tag,
        "best_val_mae": best,
        "total_seconds": round(time.time() - started, 2),
        "history": history,
        "args": vars(args),
    }
    (output_dir / f"{args.tag}_history.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

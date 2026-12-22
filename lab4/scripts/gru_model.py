import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from pooled_ridge import decode_mode, make_drivers


ROOT = Path(__file__).resolve().parents[1]
SPLIT_SEED = 2026
VAL_N = 2200


class GRUForecaster(nn.Module):
    def __init__(self, input_size, hidden_size=96, dropout=0.05, bidirectional=False):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=bidirectional,
        )
        output_size = hidden_size * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.LayerNorm(output_size),
            nn.Linear(output_size, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        # x: [batch, time, channels]
        h, _ = self.gru(x)
        return self.head(h[..., 72:, :]).squeeze(-1)


@torch.no_grad()
def predict(model, data, y_mean, y_std, truth=None, batch_size=256):
    model.eval()
    chunks = [model(data[i : i + batch_size]).cpu() for i in range(0, len(data), batch_size)]
    pred = torch.cat(chunks).numpy() * y_std + y_mean
    if truth is None:
        return pred
    return pred, float(np.abs(pred - truth).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=4026)
    parser.add_argument("--tag", default="gru_h96")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--bidirectional", action="store_true")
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
    channel_mean = drivers[train_idx].mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    channel_std = np.maximum(
        drivers[train_idx].std(axis=(0, 1), dtype=np.float64).astype(np.float32), 1e-6
    )
    drivers = (drivers - channel_mean) / channel_std
    y_mean = float(y[train_idx].mean())
    y_std = float(y[train_idx].std())

    train_x = torch.from_numpy(drivers[train_idx].copy())
    val_x = torch.from_numpy(drivers[val_idx].copy())
    train_y = torch.from_numpy(((y[train_idx] - y_mean) / y_std).astype(np.float32))
    val_y = y[val_idx]

    model = GRUForecaster(
        drivers.shape[-1],
        hidden_size=args.hidden,
        bidirectional=args.bidirectional,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.03)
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
        for start in range(0, len(order), args.batch_size):
            ids = order[start : start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            pred = model(train_x[ids])
            loss = loss_fn(pred, train_y[ids])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        val_pred, val_mae = predict(model, val_x, y_mean, y_std, val_y)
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
                    "channels": args.hidden,
                    "input_channels": int(drivers.shape[-1]),
                    "channel_mean": channel_mean,
                    "channel_std": channel_std,
                    "y_mean": y_mean,
                    "y_std": y_std,
                    "val_mae": best,
                    "epoch": epoch,
                    "seed": args.seed,
                    "architecture": "causal_one_layer_gru",
                    "bidirectional": args.bidirectional,
                },
                output_dir / f"{args.tag}_best.pt",
            )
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
    (output_dir / f"{args.tag}_history.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

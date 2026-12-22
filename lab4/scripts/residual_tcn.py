import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn

from pooled_ridge import decode_mode, make_drivers
from tcn_model import DilatedTCN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--channels", type=int, default=96)
    parser.add_argument("--lr", type=float, default=0.0015)
    parser.add_argument("--seed", type=int, default=19026)
    parser.add_argument("--tag", default="residual_centered_tcn")
    args = parser.parse_args()

    torch.set_num_threads(16)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    x = np.load("train_x.npy")
    y = np.load("train_y.npy")
    train_idx = np.load("work/base_train_idx.npy")
    base_train = np.load("work/base_train_prediction.npy").astype(np.float64)
    base_val = np.load("work/base_val_prediction.npy").astype(np.float64)
    rng = np.random.default_rng(2026)
    val_idx = np.sort(rng.choice(len(x), 2200, replace=False))

    residual_train = y[train_idx] - base_train
    residual_val = y[val_idx] - base_val
    target_train = residual_train - np.median(residual_train, axis=1, keepdims=True)
    r_mean = float(target_train.mean())
    r_std = float(target_train.std())

    drivers = make_drivers(x, decode_mode(x[..., 4]), 1).astype(np.float32)
    mean = drivers[train_idx].mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = np.maximum(
        drivers[train_idx].std(axis=(0, 1), dtype=np.float64).astype(np.float32), 1e-6
    )
    drivers = (drivers - mean) / std
    train_x = torch.from_numpy(drivers[train_idx].transpose(0, 2, 1).copy())
    val_x = torch.from_numpy(drivers[val_idx].transpose(0, 2, 1).copy())
    train_y = torch.from_numpy(((target_train - r_mean) / r_std).astype(np.float32))

    model = DilatedTCN(
        in_channels=drivers.shape[-1],
        channels=args.channels,
        context_mode="centered",
        dropout=0.05,
    )
    nn.init.zeros_(model.head[-1].weight)
    nn.init.zeros_(model.head[-1].bias)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.05
    )
    loss_fn = nn.L1Loss()
    best = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        order = torch.randperm(len(train_x))
        losses = []
        for start in range(0, len(order), 128):
            ids = order[start : start + 128]
            optimizer.zero_grad(set_to_none=True)
            pred = model(train_x[ids])
            loss = loss_fn(pred, train_y[ids])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        model.eval()
        with torch.no_grad():
            chunks = [
                model(val_x[start : start + 256]).cpu()
                for start in range(0, len(val_x), 256)
            ]
        correction = torch.cat(chunks).numpy() * r_std + r_mean
        scores = {}
        for shrink in [0.25, 0.5, 0.75, 1.0]:
            scores[shrink] = float(
                np.abs(base_val + shrink * correction - y[val_idx]).mean()
            )
        best_shrink = min(scores, key=scores.get)
        score = scores[best_shrink]
        row = {
            "epoch": epoch,
            "train_l1": float(np.mean(losses)),
            "val_mae": score,
            "shrink": best_shrink,
            "all_scores": scores,
            "seconds": round(time.time() - t0, 2),
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if score < best:
            best = score
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "channels": args.channels,
                    "input_channels": int(drivers.shape[-1]),
                    "channel_mean": mean,
                    "channel_std": std,
                    "residual_mean": r_mean,
                    "residual_std": r_std,
                    "best_shrink": best_shrink,
                    "val_mae": best,
                    "epoch": epoch,
                },
                f"work/models/{args.tag}_best.pt",
            )
            np.save(
                f"work/models/{args.tag}_val_correction.npy",
                correction.astype(np.float32),
            )
    with open(f"work/models/{args.tag}_history.json", "w", encoding="utf-8") as f:
        json.dump({"best_mae": best, "history": history}, f, indent=2)


if __name__ == "__main__":
    main()

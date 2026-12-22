import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from sklearn.metrics import mean_absolute_error


ROOT = Path(__file__).resolve().parents[1]


def decode_mode(x):
    cmd = x[..., 4]
    mode = np.empty(cmd.shape, dtype=np.float64)
    mode[:, 0] = cmd[:, 0]
    for t in range(1, cmd.shape[1]):
        mode[:, t] = np.where(cmd[:, t] != 0, cmd[:, t], mode[:, t - 1])
    return mode


def ewma(a, half_life, axis=-1):
    alpha = 1.0 - np.exp(np.log(0.5) / half_life)
    out = np.empty_like(a, dtype=np.float64)
    out[..., 0] = a[..., 0]
    for t in range(1, a.shape[-1]):
        out[..., t] = alpha * a[..., t] + (1.0 - alpha) * out[..., t - 1]
    return out


def main():
    x = np.load(ROOT / "train_x.npy")
    y = np.load(ROOT / "train_y.npy")
    mode = decode_mode(x)

    print("Target by forecast step")
    step_std = y.std(axis=0)
    for lo, hi in [(0, 24), (24, 48), (48, 72), (72, 96)]:
        print(lo + 1, hi, "mean", y[:, lo:hi].mean(), "std", y[:, lo:hi].std())
    np.savez(
        ROOT / "work" / "eda_arrays.npz",
        mode_last=mode[:, -1],
        mode_future=mode[:, 72:],
        x_future=x[:, 72:],
    )

    # Exponentially weighted historical summaries are candidate state summaries.
    names = ["load", "cooling", "disturbance", "ambient", "mode", "aux"]
    candidates = []
    for hl in [1, 2, 4, 8, 16, 32, 72]:
        hist = ewma(x[:, :72].astype(np.float64), hl)[:, -1]
        for k in [0, 1, 2, 3, 5]:
            candidates.append((f"{names[k]}_ewma_history_{hl}", hist[:, k]))
    for hl in [1, 2, 4, 8, 16, 32]:
        future = ewma(x[:, 72:].astype(np.float64), hl)[:, -1]
        for k in [0, 1, 2, 3, 4, 5]:
            candidates.append((f"{names[k]}_ewma_future_{hl}", future[:, k]))
    for w in [1, 2, 3, 4, 6, 8, 12, 24, 48, 72]:
        for k in [0, 1, 2, 3, 4, 5]:
            candidates.append((f"{names[k]}_mean_history_{w}", x[:, 72 - w : 72, k].mean(1)))
    for w in [1, 2, 3, 4, 6, 8, 12, 24, 48, 96]:
        for k in [0, 1, 2, 3, 4, 5]:
            candidates.append((f"{names[k]}_mean_future_{w}", x[:, 72 : 72 + w, k].mean(1)))
    for k in range(6):
        candidates.append((f"{names[k]}_all_mean", x[:, :, k].mean(1)))

    print("\nTop absolute correlations with y[t]")
    for t in [0, 11, 23, 47, 71, 95]:
        vals = []
        yt = y[:, t].astype(np.float64)
        for name, v in candidates:
            r = np.corrcoef(yt, v)[0, 1]
            vals.append((abs(r), r, name))
        vals.sort(reverse=True)
        print("step", t + 1, [(n, round(r, 4)) for _, r, n in vals[:10]])

    # Target increments reveal the dominant hourly forcing after the first hour.
    # Only use consecutive training labels, never test labels.
    d1 = np.diff(y.astype(np.float64), axis=1)
    print("\nCorrelations of label increments with same-time inputs")
    for t in [0, 11, 23, 47, 71, 94]:
        vals = []
        for k in range(6):
            v = x[:, 73 + t, k].astype(np.float64)
            r = np.corrcoef(d1[:, t], v)[0, 1]
            vals.append((names[k], round(r, 4)))
        m = mode[:, 73 + t]
        print("diff step", t + 2, "mode", round(np.corrcoef(d1[:, t], m)[0, 1], 4), vals)

    # Variance explained by mode means for every future hour.
    print("\nConstants and simple mode baselines")
    print("global train mean MAE", mean_absolute_error(y.ravel(), np.full(y.size, y.mean())))
    print("horizon train mean MAE", mean_absolute_error(y.ravel(), np.broadcast_to(y.mean(0), y.shape).ravel()))
    for t in [0, 23, 47, 71, 95]:
        pred = np.where(mode[:, 72 + t] > 0, y[mode[:, 72 + t] > 0, t].mean(), y[mode[:, 72 + t] < 0, t].mean())
        print("step", t + 1, "mode mean MAE", mean_absolute_error(y[:, t], pred))

    summary = {
        "target_global_mean": float(y.mean()),
        "target_global_std": float(y.std()),
        "target_step_std_first_last": [float(step_std[0]), float(step_std[-1])],
        "x_first72_mode_high_fraction": float((mode[:, :72] > 0).mean()),
        "x_future_mode_high_fraction": float((mode[:, 72:] > 0).mean()),
    }
    (ROOT / "work" / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

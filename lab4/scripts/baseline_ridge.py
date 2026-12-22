import json
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SEED = 2026
VAL_N = 2200


def decode_mode(x):
    cmd = x[..., 4]
    mode = np.empty(cmd.shape, dtype=np.float32)
    mode[:, 0] = cmd[:, 0]
    for t in range(1, cmd.shape[1]):
        mode[:, t] = np.where(cmd[:, t] != 0, cmd[:, t], mode[:, t - 1])
    return mode


def make_features(x, variant):
    x = x.astype(np.float32)
    mode = decode_mode(x)
    continuous = np.concatenate([x[..., :4], x[..., 5:]], axis=-1)
    parts = [continuous, mode[..., None]]
    if variant >= 1:
        parts.append(continuous * mode[..., None])
        parts.append(x[..., 4:5])  # Preserve explicit switch/command timing.
    if variant >= 2:
        parts.append(continuous * continuous)
        parts.append(continuous * continuous * mode[..., None])
    if variant >= 3:
        # Nonlinear cooling interaction with thermal drivers.
        cooling = continuous[..., 1:2]
        parts.append(cooling * continuous)
        parts.append(cooling * continuous * mode[..., None])
    if variant >= 4:
        load = continuous[..., 0:1]
        cooling = continuous[..., 1:2]
        # Residual analysis identified the convective term cool * load^2 as the
        # dominant missing nonlinearity.
        parts.append(cooling * load * load)
        parts.append(cooling * load * load * mode[..., None])
        parts.append(load**3)
        parts.append(load**3 * mode[..., None])
    if variant >= 5:
        # Complete all cross-variable quadratic interactions, in each mode.
        pairs = []
        for i in range(5):
            for j in range(i + 1, 5):
                # cool_i interactions already appeared in variant 3.
                if i == 1:
                    continue
                pairs.append(continuous[..., i : i + 1] * continuous[..., j : j + 1])
        pair_tensor = np.concatenate(pairs, axis=-1)
        parts.append(pair_tensor)
        parts.append(pair_tensor * mode[..., None])
    if variant >= 6:
        load = continuous[..., 0:1]
        cooling = continuous[..., 1:2]
        targeted = [cooling * load * continuous[..., k : k + 1] for k in range(5)]
        targeted.append(cooling * load * load * cooling)
        target_tensor = np.concatenate(targeted, axis=-1)
        parts.append(target_tensor)
        parts.append(target_tensor * mode[..., None])
    out = np.concatenate(parts, axis=-1)
    return out.reshape(len(x), -1)


def centered_gram(x, y):
    xm = x.mean(axis=0, dtype=np.float64)
    ym = y.mean(axis=0, dtype=np.float64)
    xc = x - xm
    yc = y - ym
    gram = (xc.T @ xc) / len(x)
    cross = (xc.T @ yc) / len(x)
    return xm, ym, gram, cross


def fit_predict(x_train, y_train, x_val, alphas):
    xm, ym, gram, cross = centered_gram(x_train, y_train)
    eye = np.eye(gram.shape[0])
    results = {}
    for alpha in alphas:
        coef = np.linalg.solve(gram + alpha * eye, cross)
        pred = (x_val - xm) @ coef + ym
        mae = float(np.abs(pred - y_val).mean())
        results[alpha] = (mae, pred.astype(np.float32))
        print(f"alpha={alpha:g} MAE={mae:.6f}", flush=True)
    return results


if __name__ == "__main__":
    import sys

    x = np.load(ROOT / "train_x.npy")
    y = np.load(ROOT / "train_y.npy").astype(np.float64)
    rng = np.random.default_rng(SEED)
    val_idx = np.sort(rng.choice(len(x), VAL_N, replace=False))
    train_idx = np.setdiff1d(np.arange(len(x)), val_idx)
    y_val = y[val_idx]
    global y_train

    report = {}
    prediction_cache = {}
    variants = [int(v) for v in sys.argv[1:]] or list(range(7))
    for variant in variants:
        print(f"\n=== feature variant {variant} ===", flush=True)
        t0 = time.time()
        features = make_features(x, variant)
        print("shape", features.shape, "build_s", round(time.time() - t0, 2), flush=True)
        y_train = y[train_idx]
        # Correct the y_val lookup inside fit_predict through its global variable.
        y_val = None
        alphas = (
            [0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0]
            if variant >= 3
            else [0.01, 0.1, 1.0, 10.0, 100.0]
        )
        # Inline wrapper to avoid rebinding the outer y_val used below.
        xm, ym, gram, cross = centered_gram(features[train_idx], y[train_idx])
        eye = np.eye(gram.shape[0])
        best = (float("inf"), None, None)
        for alpha in alphas:
            coef = np.linalg.solve(gram + alpha * eye, cross)
            pred = (features[val_idx] - xm) @ coef + ym
            mae = float(np.abs(pred - y[val_idx]).mean())
            print(f"alpha={alpha:g} MAE={mae:.6f}", flush=True)
            if mae < best[0]:
                best = (mae, alpha, pred.astype(np.float32))
        report[f"ridge_v{variant}"] = {
            "best_mae": best[0],
            "alpha": best[1],
            "n_features": int(features.shape[1]),
        }
        prediction_cache[f"ridge_v{variant}"] = best[2]
        print("variant", variant, "seconds", round(time.time() - t0, 2), flush=True)
        del features

    np.savez_compressed(
        ROOT / "work" / f"ridge_val_v{variants[0]}.npz",
        val_idx=val_idx,
        **prediction_cache,
    )
    (ROOT / "work" / "ridge_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))

import json
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SEED = 2026
VAL_N = 2200


def decode_mode(cmd):
    mode = np.empty(cmd.shape, dtype=np.float32)
    mode[:, 0] = cmd[:, 0]
    for t in range(1, cmd.shape[1]):
        mode[:, t] = np.where(cmd[:, t] != 0, cmd[:, t], mode[:, t - 1])
    return mode


def ewma_causal(a, half_life):
    alpha = np.float32(1.0 - np.exp(np.log(0.5) / half_life))
    out = np.empty_like(a, dtype=np.float32)
    out[:, 0] = a[:, 0]
    for t in range(1, a.shape[1]):
        out[:, t] = alpha * a[:, t] + (np.float32(1.0) - alpha) * out[:, t - 1]
    return out


def make_drivers(x, mode, variant):
    load = x[..., 0]
    cool = x[..., 1]
    dist = x[..., 2]
    amb = x[..., 3]
    aux = x[..., 5]
    cmd = x[..., 4]
    basic = [load, cool, dist, amb, aux, mode, cmd]
    if variant == 0:
        return np.stack(basic, axis=-1)
    extended = basic + [
        load * load,
        load**3,
        cool * load,
        cool * mode,
        cool * load * load,
        cool * load * load * mode,
        load * mode,
        load * load * mode,
        load**3 * mode,
        aux * mode,
        dist * mode,
        amb * mode,
        dist * dist,
        amb * amb,
        aux * aux,
        cool * dist,
        cool * amb,
        cool * aux,
    ]
    if variant == 1:
        return np.stack(extended, axis=-1)
    # Additional pairwise products and convective cubic terms.
    more = extended + [
        load * dist,
        load * amb,
        load * aux,
        dist * amb,
        dist * aux,
        amb * aux,
        cool * load * dist,
        cool * load * amb,
        cool * load * aux,
        cool * cool * load,
        abs(cool),
        abs(load),
    ]
    return np.stack(more, axis=-1)


def current_features(x, mode, variant):
    load = x[..., 0]
    cool = x[..., 1]
    dist = x[..., 2]
    amb = x[..., 3]
    aux = x[..., 5]
    cmd = x[..., 4]
    parts = [load, cool, dist, amb, aux, mode, cmd]
    if variant >= 1:
        parts.extend(
            [
                load * load,
                load**3,
                mode * load,
                mode * load * load,
                mode * load**3,
                cool * load,
                cool * load * load,
                cool * load * load * mode,
                cool * cool * load,
                mode * cmd,
                abs(cmd),
            ]
        )
    return np.stack(parts, axis=-1)[:, 72:, :]


def make_features(x, mode, variant, half_lives):
    drivers = make_drivers(x, mode, variant)
    blocks = [current_features(x, mode, variant)]
    for hl in half_lives:
        blocks.append(ewma_causal(drivers, hl)[:, 72:, :])
    return np.concatenate(blocks, axis=-1).astype(np.float32)


def pooled_gram(features, y, train_idx, batch_samples=800):
    p = features.shape[-1]
    count = 0
    sum_x = np.zeros(p, dtype=np.float64)
    sum_y = 0.0
    sum_y2 = 0.0
    # Two passes are unnecessary: centered values are accumulated with exact
    # pairwise products per batch followed by the parallel-axis correction.
    for start in range(0, len(train_idx), batch_samples):
        ids = train_idx[start : start + batch_samples]
        xb = features[ids].reshape(-1, p).astype(np.float64)
        yb = y[ids].reshape(-1).astype(np.float64)
        sum_x += xb.sum(axis=0)
        sum_y += yb.sum()
        sum_y2 += (yb * yb).sum()
        count += len(yb)
        del xb, yb

    xm = sum_x / count
    ym = sum_y / count
    gram = np.zeros((p, p), dtype=np.float64)
    cross = np.zeros(p, dtype=np.float64)
    yvar = 0.0
    for start in range(0, len(train_idx), batch_samples):
        ids = train_idx[start : start + batch_samples]
        xb = features[ids].reshape(-1, p).astype(np.float64)
        yb = y[ids].reshape(-1).astype(np.float64) - ym
        xb -= xm
        gram += xb.T @ xb
        cross += xb.T @ yb
        yvar += (yb * yb).sum()
        del xb, yb
    gram /= count
    cross /= count
    return xm, ym, gram, cross, count, yvar / count


def main():
    variants = [int(v) for v in sys.argv[1:]] or [0, 1, 2]
    x = np.load(ROOT / "train_x.npy")
    y = np.load(ROOT / "train_y.npy")
    rng = np.random.default_rng(SEED)
    val_idx = np.sort(rng.choice(len(x), VAL_N, replace=False))
    train_idx = np.setdiff1d(np.arange(len(x)), val_idx)
    mode = decode_mode(x[..., 4])
    report_path = ROOT / "work" / "pooled_ridge_results.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}

    for variant in variants:
        t0 = time.time()
        half_lives = [1, 2, 4, 8, 16, 32, 64, 128]
        features = make_features(x, mode, variant, half_lives)
        print(f"\nvariant={variant} features={features.shape} build_s={time.time()-t0:.1f}", flush=True)
        xm, ym, gram, cross, count, yvar = pooled_gram(features, y, train_idx)
        eye = np.eye(gram.shape[0])
        best = (float("inf"), None, None)
        for alpha in [1e-5, 1e-4, 1e-3, 0.003, 0.01, 0.03, 0.1]:
            coef = np.linalg.solve(gram + alpha * eye, cross)
            # Validation prediction is independent sample by sample; this loop
            # merely vectorizes arithmetic for evaluation.
            pred = ((features[val_idx] - xm) @ coef + ym).astype(np.float32)
            mae = float(np.abs(pred - y[val_idx]).mean())
            print(f"alpha={alpha:g} MAE={mae:.6f}", flush=True)
            if mae < best[0]:
                best = (mae, alpha, pred)
        report[f"pooled_ridge_v{variant}"] = {
            "best_mae": best[0],
            "alpha": best[1],
            "n_features": int(features.shape[-1]),
            "train_pooled_rows": int(count),
            "seconds": round(time.time() - t0, 2),
        }
        np.savez_compressed(
            ROOT / "work" / f"pooled_ridge_val_v{variant}.npz",
            val_idx=val_idx,
            prediction=best[2],
        )
        del features

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

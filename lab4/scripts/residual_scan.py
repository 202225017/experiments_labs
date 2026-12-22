from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def decode_mode(x):
    cmd = x[..., 4]
    mode = np.empty(cmd.shape, dtype=np.float64)
    mode[:, 0] = cmd[:, 0]
    for t in range(1, cmd.shape[1]):
        mode[:, t] = np.where(cmd[:, t] != 0, cmd[:, t], mode[:, t - 1])
    return mode


def corr_rows(a, b):
    # a, b: [n_samples, n_horizons].
    ac = a - a.mean(0)
    bc = b - b.mean(0)
    return (ac * bc).sum(0) / (np.sqrt((ac * ac).sum(0) * (bc * bc).sum(0)) + 1e-12)


def main():
    x = np.load(ROOT / "train_x.npy")
    y = np.load(ROOT / "train_y.npy")
    vi = np.load(ROOT / "work" / "models" / "tcn_direct_c80_ft_val_idx.npy")
    xv = x[vi].astype(np.float64)
    mode = decode_mode(xv)
    e = np.load(ROOT / "work" / "models" / "tcn_direct_c80_ft_val_prediction.npy") - y[vi]
    names = ["load", "cool", "dist", "amb", "aux"]
    c = np.stack([xv[..., 0], xv[..., 1], xv[..., 2], xv[..., 3], xv[..., 5]], axis=-1)
    c = c[:, 72:, :]
    m = mode[:, 72:]

    candidates = {}

    def add(name, arr):
        candidates[name] = arr.reshape(len(xv), 96)

    for i in range(5):
        add(names[i], c[..., i])
        add(names[i] + "^2", c[..., i] ** 2)
        add(names[i] + "^2*mode", c[..., i] ** 2 * m)
        add(names[i] + "^3", c[..., i] ** 3)
        add(names[i] + "^3*mode", c[..., i] ** 3 * m)
        add(names[i] + "*switch", c[..., i] * np.abs(xv[:, 72:, 4]))
        add("abs_" + names[i], np.abs(c[..., i]))
        add("exp_" + names[i], np.exp(np.clip(c[..., i], -3, 3)))
    for i in range(5):
        for j in range(i + 1, 5):
            prod = c[..., i] * c[..., j]
            add(names[i] + "*" + names[j], prod)
            add(names[i] + "*" + names[j] + "*mode", prod * m)
    # Leading nonlinear monomials suggested by convective heat transfer.
    for i in range(5):
        for j in range(5):
            if i <= j:
                add("cool*" + names[i] + "*" + names[j], c[..., 1] * c[..., i] * c[..., j])

    scored = []
    for name, a in candidates.items():
        r = corr_rows(a, e)
        scored.append((float(np.mean(np.abs(r))), float(np.sqrt(np.mean(r * r))), float(r[np.argmax(np.abs(r))]), name))
    scored.sort(reverse=True)
    print("Top same-time nonlinear residual correlations")
    for avg, rms, peak, name in scored[:40]:
        print(f"{name:32s} mean|r|={avg:.4f} rms={rms:.4f} peak={peak:.4f}")

    # Scan all raw-time features against residuals to see whether alignment itself
    # left an obvious missing interaction.
    scan = []
    for k in range(5):
        for lag in range(168):
            a = xv[:, lag, k]
            # Transposing not needed: same lag feature is correlated with each horizon.
            ac = a - a.mean()
            r = ((e - e.mean(0)) * ac[:, None]).sum(0) / (
                np.sqrt((e - e.mean(0)).__pow__(2).sum(0) * (ac * ac).sum()) + 1e-12
            )
            scan.append((float(np.sqrt(np.mean(r * r))), k, lag, float(r[np.argmax(np.abs(r))])))
    print("\nTop raw feature lags correlated with v3 residual")
    for v in sorted(scan, reverse=True)[:20]:
        print(v)


if __name__ == "__main__":
    main()

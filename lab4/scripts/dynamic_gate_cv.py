import numpy as np
from scipy.optimize import minimize


y = np.load("train_y.npy")
vi = np.load("work/models/tcn_direct_c80_ft_val_idx.npy")
yt = y[vi]
names = [
    "tcn_direct_c80_ft",
    "gru_h96",
    "tcn_deep_c64",
    "bigru_h64",
    "tcn_c128_ft2",
    "transformer_conv_h80",
    "tcn_c112_seed2",
    "tcn_c128_seed2_ft",
    "tcn_centered_c128_ft",
    "tcn_centered_driver2_c96_ft",
    "tcn_centered_c128_seed2_ft",
    "tcn_global_c128",
]
P = np.stack(
    [np.load(f"work/models/{name}_val_prediction.npy") for name in names]
).astype(np.float64)
k, n, horizons = P.shape

cmd = np.load("train_x.npy")[vi, :, 4]
mode = np.where(cmd != 0, cmd, np.nan)
mode = np.array(
    [np.maximum.accumulate(np.where(np.isnan(row), -np.inf, row)) for row in mode]
)[:, 72:]
mode = np.where(mode > 0, 1.0, -1.0)
u = np.linspace(-1.0, 1.0, horizons)[None, :]
basis_sets = {
    "static": np.stack([np.ones((n, horizons))], axis=-1),
    "linear": np.stack(
        [
            np.ones((n, horizons)),
            mode,
            np.broadcast_to(u, (n, horizons)),
            mode * u,
        ],
        axis=-1,
    ),
    "poly3": np.stack(
        [
            np.ones((n, horizons)),
            mode,
            np.broadcast_to(u, (n, horizons)),
            np.broadcast_to(u**2, (n, horizons)),
            np.broadcast_to(u**3, (n, horizons)),
            mode * u,
            mode * u**2,
            mode * u**3,
        ],
        axis=-1,
    ),
    "fourier": np.stack(
        [
            np.ones((n, horizons)),
            mode,
            np.broadcast_to(np.cos(np.pi * u), (n, horizons)),
            np.broadcast_to(np.sin(np.pi * u), (n, horizons)),
            np.broadcast_to(np.cos(2 * np.pi * u), (n, horizons)),
            np.broadcast_to(np.sin(2 * np.pi * u), (n, horizons)),
            mode * np.cos(np.pi * u),
            mode * np.sin(np.pi * u),
        ],
        axis=-1,
    ),
}


def fit_gate(train_ids, basis, reg=1e-4):
    B = basis.shape[-1]
    xb = basis[train_ids]
    yb = yt[train_ids]
    pb = P[:, train_ids, :]
    initial = np.zeros((k, B))
    initial[:, 0] = np.log(np.ones(k) / k)

    def value_gradient(flat):
        coef = flat.reshape(k, B)
        logits = np.einsum("ntb,kb->knt", xb, coef)
        logits -= logits.max(axis=2, keepdims=True)
        exp_logits = np.exp(logits)
        weights = exp_logits / exp_logits.sum(axis=2, keepdims=True)
        pred = np.sum(weights * pb, axis=0)
        residual = pred - yb
        value = np.abs(residual).mean()
        sign = np.sign(residual) / residual.size
        direct = sign[None, :, :] * pb
        projected = weights * (direct - np.sum(weights * direct, axis=0, keepdims=True))
        gradient = np.einsum("knt,ntb->kb", projected, xb)
        value += reg * np.sum(coef * coef)
        gradient += 2 * reg * coef
        return float(value), gradient.ravel()

    result = minimize(
        lambda z: value_gradient(z)[0],
        initial.ravel(),
        jac=lambda z: value_gradient(z)[1],
        method="L-BFGS-B",
        options={"maxiter": 120, "ftol": 1e-10},
    )
    return result.x.reshape(k, B)


def predict_gate(test_ids, basis, coef):
    xb = basis[test_ids]
    pb = P[:, test_ids, :]
    logits = np.einsum("ntb,kb->knt", xb, coef)
    logits -= logits.max(axis=0, keepdims=True)
    weights = np.exp(logits)
    weights /= weights.sum(axis=0, keepdims=True)
    return np.sum(weights * pb, axis=0)


rng = np.random.default_rng(162026)
results = []
for split in range(5):
    ids = rng.permutation(n)
    train_ids = ids[: n // 2]
    test_ids = ids[n // 2 :]
    scores = []
    for name in ["static", "linear", "poly3", "fourier"]:
        basis = basis_sets[name]
        coef = fit_gate(train_ids, basis)
        pred = predict_gate(test_ids, basis, coef)
        scores.append(float(np.abs(pred - yt[test_ids]).mean()))
    results.append(scores)
    print("split", split, dict(zip(["static", "linear", "poly3", "fourier"], scores)), flush=True)

scores = np.asarray(results)
keys = ["static", "linear", "poly3", "fourier"]
print("nested means", dict(zip(keys, scores.mean(axis=0))))
for index in range(1, len(keys)):
    print(
        keys[index],
        "wins/static",
        int((scores[:, index] < scores[:, 0]).sum()),
        "/",
        len(scores),
        "mean gain",
        float((scores[:, 0] - scores[:, index]).mean()),
    )

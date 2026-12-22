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
P = np.stack([np.load(f"work/models/{name}_val_prediction.npy") for name in names])
k = len(names)


def fit_simplex(matrix, target):
    initial = np.ones(k) / k

    def objective(w):
        return np.abs(w @ matrix - target).mean()

    def gradient(w):
        return np.sign(w @ matrix - target) @ matrix.T / len(target)

    result = minimize(
        objective,
        initial,
        jac=gradient,
        method="SLSQP",
        bounds=[(0, 1)] * k,
        constraints={
            "type": "eq",
            "fun": lambda w: w.sum() - 1,
            "jac": lambda w: np.ones_like(w),
        },
        options={"ftol": 1e-11, "maxiter": 500},
    )
    return result.x


global_weights = fit_simplex(P.reshape(k, -1), yt.ravel())
global_pred = np.tensordot(global_weights, P, axes=(0, 0))
print("global", np.abs(global_pred - yt).mean(), global_weights)

horizon_pred = np.empty_like(yt)
horizon_weights = []
for t in range(96):
    w = fit_simplex(P[:, :, t], yt[:, t])
    horizon_pred[:, t] = w @ P[:, :, t]
    horizon_weights.append(w)
print("horizon oracle-fit", np.abs(horizon_pred - yt).mean())
print("horizon improvement", np.abs(global_pred - yt).mean() - np.abs(horizon_pred - yt).mean())
print("weights t=0", np.round(horizon_weights[0], 4))
print("weights t=95", np.round(horizon_weights[-1], 4))

# Exposure: mode at each forecast position.
cmd = np.load("train_x.npy")[vi, :, 4]
mode = np.where(cmd != 0, cmd, np.nan)
mode = np.array(
    [np.maximum.accumulate(np.where(np.isnan(row), -np.inf, row)) for row in mode]
)[:, 72:]
print("mode high fraction", (mode > 0).mean())

gate_pred = np.empty_like(yt)
for state in [-1, 1]:
    mask = mode == state
    for t in range(96):
        ids = mask[:, t]
        w = fit_simplex(P[:, ids, t], yt[ids, t])
        gate_pred[ids, t] = P[:, ids, t].T @ w
print("horizon-mode oracle-fit", np.abs(gate_pred - yt).mean())
print("horizon-mode improvement", np.abs(global_pred - yt).mean() - np.abs(gate_pred - yt).mean())

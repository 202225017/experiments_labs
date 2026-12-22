import numpy as np
from scipy.optimize import minimize


y = np.load("train_y.npy")
vi = np.load("work/models/tcn_direct_c80_ft_val_idx.npy")
yt = y[vi]
old = [
    "tcn_direct_c80_ft",
    "tcn_c128_ft2",
    "transformer_conv_h80",
    "tcn_c128_seed2_ft",
    "tcn_centered_c128_ft",
    "tcn_centered_driver2_c96_ft",
    "tcn_centered_c128_seed2_ft",
    "tcn_global_c128_ft",
    "tcn_thermal_c128_ft",
    "tcn_thermal_only_c128",
    "tcn_thermal_c128_seed2",
]
new = [
    "tcn_c128_ft2",
    "tcn_c128_seed2_ft",
    "tcn_centered_c128_ft",
    "tcn_centered_c128_seed2_ft",
    "tcn_global_c128_ft",
    "tcn_multithermal_c128_ft",
    "tcn_multithermal_causal_c128_ft",
    "tcn_multithermal8_causal_c128_ft",
    "tcn_global_multithermal8_causal_c128_ft",
    "tcn_multithermal_driver2_causal_c128_ft",
]
cache = {
    name: np.load(f"work/models/{name}_val_prediction.npy").reshape(-1)
    for name in set(old + new)
}
Y = yt.ravel()
rng = np.random.default_rng(142026)
results = []
weights = []
for _ in range(40):
    ids = rng.permutation(len(Y))
    train_ids = ids[: len(Y) // 2]
    test_ids = ids[len(Y) // 2 :]
    scores = []
    for names in [old, new]:
        matrix = np.stack([cache[name] for name in names])
        k = len(names)
        initial = np.ones(k) / k

        def objective(w):
            return np.abs(w @ matrix[:, train_ids] - Y[train_ids]).mean()

        def gradient(w):
            return (
                np.sign(w @ matrix[:, train_ids] - Y[train_ids])
                @ matrix[:, train_ids].T
                / len(train_ids)
            )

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
            options={"ftol": 1e-12, "maxiter": 1000},
        )
        scores.append(float(np.abs(result.x @ matrix[:, test_ids] - Y[test_ids]).mean()))
        if names is new:
            weights.append(result.x)
    results.append(scores)

scores = np.asarray(results)
print("old/new nested means:", scores.mean(0))
print("new wins:", int((scores[:, 1] < scores[:, 0]).sum()), "/", len(scores))
print("mean gain:", float((scores[:, 0] - scores[:, 1]).mean()))
print("new mean weights:", np.round(np.mean(weights, axis=0), 6))
print("new std weights:", np.round(np.std(weights, axis=0), 6))

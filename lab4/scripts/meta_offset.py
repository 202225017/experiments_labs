import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from pooled_ridge import decode_mode, make_drivers


y = np.load("train_y.npy")
x = np.load("train_x.npy")
vi = np.load("work/models/tcn_direct_c80_ft_val_idx.npy")
yt = y[vi]
xv = x[vi]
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
]
weights = np.array(
    [
        0.040357,
        0.020537,
        0.027358,
        0.015963,
        0.318663,
        0.024026,
        0.010204,
        0.130606,
        0.101809,
        0.072667,
        0.237809,
    ]
)
predictions = np.stack(
    [np.load(f"work/models/{name}_val_prediction.npy") for name in names]
)
base = np.tensordot(weights, predictions, axes=(0, 0))
error = base - yt
target = np.median(error, axis=1)

drivers = make_drivers(xv, decode_mode(xv[..., 4]), 1).astype(np.float64)
feature_blocks = []
for start, end in [(0, 72), (72, 96), (96, 120), (120, 144), (144, 168)]:
    segment = drivers[:, start:end]
    feature_blocks.extend(
        [
            segment.mean(axis=1),
            segment.std(axis=1),
            segment[:, -1],
        ]
    )
for half_life in [2, 4, 8, 16, 32, 64, 128]:
    alpha = 1.0 - np.exp(np.log(0.5) / half_life)
    state = drivers[:, 0]
    for t in range(1, 168):
        state = alpha * drivers[:, t] + (1.0 - alpha) * state
    feature_blocks.append(state)

# Component prediction summaries and model disagreement are allowed because
# every component prediction is still a function of only the corresponding sample.
feature_blocks.append(predictions.mean(axis=2).T)
feature_blocks.append(np.std(predictions, axis=2).T)
feature_blocks.append(np.stack(
    [
        predictions[:, :, :24].mean(axis=2),
        predictions[:, :, 24:48].mean(axis=2),
        predictions[:, :, 48:72].mean(axis=2),
        predictions[:, :, 72:].mean(axis=2),
    ],
    axis=-1,
).transpose(1, 0, 2).reshape(len(xv), -1))
features = np.concatenate(feature_blocks, axis=1)

rng = np.random.default_rng(152026)
rows = []
for split in range(30):
    ids = rng.permutation(len(yt))
    tr = ids[: len(ids) // 2]
    te = ids[len(ids) // 2 :]
    scaler = StandardScaler().fit(features[tr])
    xtr = scaler.transform(features[tr])
    xte = scaler.transform(features[te])
    for alpha in [1, 10, 100, 300, 1000, 3000, 10000]:
        model = Ridge(alpha=alpha).fit(xtr, target[tr])
        correction = model.predict(xte)
        for shrink in [0.25, 0.5, 0.75, 1.0]:
            corrected = base[te] + shrink * correction[:, None]
            rows.append(
                (
                    split,
                    alpha,
                    shrink,
                    float(np.abs(corrected - yt[te]).mean()),
                    float(np.abs(base[te] - yt[te]).mean()),
                )
            )

values = np.asarray(rows)
for alpha in [1, 10, 100, 300, 1000, 3000, 10000]:
    for shrink in [0.25, 0.5, 0.75, 1.0]:
        subset = values[(values[:, 1] == alpha) & (values[:, 2] == shrink)]
        print(
            f"alpha={alpha:5g} shrink={shrink:.2f} "
            f"corrected={subset[:, 3].mean():.6f} "
            f"base={subset[:, 4].mean():.6f} "
            f"wins={int((subset[:, 3] < subset[:, 4]).sum())}/{len(subset)}"
        )

print("target std", target.std(), "correlation with base sample mean", np.corrcoef(target, base.mean(1))[0, 1])

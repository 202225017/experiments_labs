import json

import numpy as np
import torch

from make_submission import load_predict


torch.set_num_threads(16)
train_x = np.load("train_x.npy")
y = np.load("train_y.npy")
rng = np.random.default_rng(2026)
val_idx = np.sort(rng.choice(len(train_x), 2200, replace=False))
mask = np.ones(len(train_x), dtype=bool)
mask[val_idx] = False
train_idx = np.flatnonzero(mask)

specs = [
    ("tcn_direct_c80_ft", 0.020409),
    ("gru_h96", 0.001189),
    ("tcn_c128_ft2", 0.272039),
    ("transformer_conv_h80", 0.016027),
    ("tcn_c128_seed2_ft", 0.117818),
    ("tcn_centered_c128_ft", 0.028479),
    ("tcn_centered_driver2_c96_ft", 0.025237),
    ("tcn_centered_c128_seed2_ft", 0.176346),
    ("tcn_global_c128_ft", 0.062011),
    ("tcn_thermal_c128_ft", 0.186665),
    ("tcn_thermal_only_c128", 0.093781),
]
total = sum(weight for _, weight in specs)
specs = [(name, weight / total) for name, weight in specs]

base_train = np.zeros((len(train_idx), 96), dtype=np.float64)
for name, weight in specs:
    prediction = load_predict(name, train_x[train_idx])
    print(name, weight, float(prediction.min()), float(prediction.max()), flush=True)
    base_train += weight * prediction

base_val = np.zeros((len(val_idx), 96), dtype=np.float64)
for name, weight in specs:
    base_val += weight * np.load(f"work/models/{name}_val_prediction.npy")

np.save("work/base_train_prediction.npy", base_train.astype(np.float32))
np.save("work/base_val_prediction.npy", base_val.astype(np.float32))
np.save("work/base_train_idx.npy", train_idx)
print(
    json.dumps(
        {
            "train_mae": float(np.abs(base_train - y[train_idx]).mean()),
            "val_mae": float(np.abs(base_val - y[val_idx]).mean()),
            "specs": specs,
        },
        indent=2,
    )
)

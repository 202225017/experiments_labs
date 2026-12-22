from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from experiment_ensemble_features import quota_predict


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
LOGS = OUT / "logs"
SEED = 20261123
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(12)


class FeatureMLP(torch.nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.LayerNorm(input_dim),
            torch.nn.Linear(input_dim, 384),
            torch.nn.GELU(),
            torch.nn.Dropout(0.45),
            torch.nn.Linear(384, 96),
            torch.nn.GELU(),
            torch.nn.Dropout(0.25),
            torch.nn.Linear(96, 10),
        )

    def forward(self, x):
        return self.layers(x)


def predict_tta(model, valid_views, views=4):
    model.eval()
    values = []
    with torch.no_grad():
        for view in range(views):
            logits = model(torch.from_numpy(valid_views[:, view]))
            values.append(torch.softmax(logits, dim=1).numpy())
    return np.mean(values, axis=0)


def train_fold(fold, train_x, train_y, valid_views, valid_y):
    scaler = StandardScaler()
    train_x = scaler.fit_transform(train_x).astype(np.float32)
    valid_scaled = scaler.transform(
        valid_views.reshape(-1, valid_views.shape[-1])
    ).reshape(valid_views.shape).astype(np.float32)
    model = FeatureMLP(train_x.shape[1])
    class_values = np.unique(train_y)
    weights = compute_class_weight("balanced", classes=class_values, y=train_y)
    class_weight = np.zeros(10, dtype=np.float32)
    for label, weight in zip(class_values, weights):
        class_weight[label] = weight
    loss_function = torch.nn.CrossEntropyLoss(
        weight=torch.from_numpy(class_weight)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1.2e-3, weight_decay=2e-3
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=70)
    generator = torch.Generator().manual_seed(SEED + fold)
    x_tensor = torch.from_numpy(train_x)
    y_tensor = torch.from_numpy(train_y.astype(np.int64))
    best_f1 = -1.0
    best_epoch = -1
    best_state = None
    started = time.perf_counter()
    for epoch in range(1, 71):
        model.train()
        permutation = torch.randperm(len(x_tensor), generator=generator)
        total_loss = 0.0
        for start in range(0, len(x_tensor), 128):
            indices = permutation[start : start + 128]
            logits = model(x_tensor[indices])
            loss = loss_function(logits, y_tensor[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss) * len(indices)
        scheduler.step()
        probability = predict_tta(model, valid_scaled)
        prediction = probability.argmax(axis=1)
        macro_f1 = f1_score(valid_y, prediction, average="macro")
        if epoch % 10 == 0 or macro_f1 > best_f1:
            print(
                f"mlp_fold{fold} epoch={epoch} loss={total_loss/len(x_tensor):.4f} "
                f"val_acc={accuracy_score(valid_y, prediction):.4f} "
                f"val_macro_f1={macro_f1:.4f}"
            )
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    probability = predict_tta(model, valid_scaled)
    return probability, {
        "fold": fold,
        "best_epoch": best_epoch,
        "macro_f1": float(best_f1),
        "seconds": time.perf_counter() - started,
    }, model, scaler


if __name__ == "__main__":
    train_df = pd.read_csv(ROOT / "student_package" / "train.csv", dtype={"image_id": str})
    labels = train_df["label"].to_numpy(dtype=int)
    mobile = np.load(OUT / "mobilenetv2_features.npz")
    efficient = np.load(OUT / "efficientnetb0_features.npz")
    sources = mobile["source_indices"]
    features = np.concatenate(
        [mobile["train_features"], efficient["train_features"]], axis=1
    )
    valid_views = np.concatenate(
        [
            mobile["train_features"].reshape(len(labels), 6, -1),
            efficient["train_features"].reshape(len(labels), 6, -1),
        ],
        axis=2,
    )
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    probability = np.zeros((len(labels), 10), dtype=np.float32)
    fold_results = []
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(valid_views[:, 0], labels), 1):
        expanded = np.flatnonzero(np.isin(sources, train_idx))
        fold_probability, result, _, _ = train_fold(
            fold,
            features[expanded],
            labels[sources[expanded]],
            valid_views[valid_idx],
            labels[valid_idx],
        )
        probability[valid_idx] = fold_probability
        fold_results.append(result)
    prediction = probability.argmax(axis=1)
    quota_prediction = quota_predict(
        probability, np.bincount(labels, minlength=10).tolist()
    )
    result = {
        "model": "dual_backbone_feature_mlp",
        "accuracy": float(accuracy_score(labels, prediction)),
        "macro_f1": float(f1_score(labels, prediction, average="macro")),
        "quota_accuracy": float(accuracy_score(labels, quota_prediction)),
        "quota_macro_f1": float(f1_score(labels, quota_prediction, average="macro")),
        "per_class_f1": {
            str(label): float(
                f1_score(labels == label, prediction == label, zero_division=0)
            )
            for label in range(10)
        },
        "folds": fold_results,
    }
    (LOGS / "feature_mlp.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        OUT / "feature_mlp_probabilities.npz", labels=labels, probability=probability
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))

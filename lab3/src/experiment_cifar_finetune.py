from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight

from experiment_cifar_pretrained import (
    MEAN,
    MODELS,
    STD,
    OfficialCifarResNet,
    load_images,
    predict_tta,
    preprocess,
)
from experiment_ensemble_features import quota_predict


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "student_package"
OUT = ROOT / "outputs"
LOGS = OUT / "logs"
SEED = 20261123
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(12)


def augmented_views(images: np.ndarray, repeats: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    values = []
    sources = []
    for repeat in range(repeats):
        for index, image in enumerate(images):
            augmented = image.astype(np.float32)
            if repeat == 1:
                augmented = np.ascontiguousarray(augmented[:, ::-1])
            elif repeat == 2:
                angle = rng.uniform(-7.0, 7.0)
                matrix = cv2.getRotationMatrix2D((16, 16), angle, 1.0)
                augmented = cv2.warpAffine(
                    augmented,
                    matrix,
                    (32, 32),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
            padded = np.pad(augmented, ((4, 4), (4, 4), (0, 0)), mode="reflect")
            left = int(rng.integers(0, 9))
            top = int(rng.integers(0, 9))
            augmented = padded[top : top + 32, left : left + 32]
            if repeat == 1 and rng.random() < 0.5:
                augmented = np.ascontiguousarray(augmented[:, ::-1])
            values.append(np.clip(augmented, 0, 255))
            sources.append(index)
    return np.asarray(values, dtype=np.float32), np.asarray(sources)


@torch.no_grad()
def predict_raw(model, images: np.ndarray):
    model.eval()
    probabilities = []
    for start in range(0, len(images), 128):
        logits = model(preprocess(images[start : start + 128]))
        probabilities.append(torch.softmax(logits, dim=1).numpy())
    return np.concatenate(probabilities, axis=0)


def train_fold(
    fold,
    train_images,
    train_labels,
    valid_images,
    valid_labels,
    test_images,
    blocks_per_stage,
    checkpoint_name,
):
    train_views, source_indices = augmented_views(train_images, repeats=3)
    expanded_labels = train_labels[source_indices]
    model = OfficialCifarResNet(blocks_per_stage)
    state_dict = torch.load(MODELS / checkpoint_name, map_location="cpu")
    model.load_state_dict(state_dict)
    for parameter in model.parameters():
        parameter.requires_grad = True

    class_values = np.unique(train_labels)
    weights = compute_class_weight("balanced", classes=class_values, y=train_labels)
    class_weight = np.ones(10, dtype=np.float32)
    for label, weight in zip(class_values, weights):
        class_weight[label] = weight
    criterion = torch.nn.CrossEntropyLoss(weight=torch.from_numpy(class_weight))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1.2e-4, weight_decay=5e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=12)
    generator = torch.Generator().manual_seed(SEED + fold)
    inputs = preprocess(train_views)
    targets = torch.from_numpy(expanded_labels.astype(np.int64))

    best_f1 = -1.0
    best_epoch = -1
    best_state = None
    stale = 0
    started = time.perf_counter()
    for epoch in range(1, 13):
        model.train()
        permutation = torch.randperm(len(inputs), generator=generator)
        total_loss = 0.0
        for start in range(0, len(inputs), 64):
            indices = permutation[start : start + 64]
            logits = model(inputs[indices])
            loss = criterion(logits, targets[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss) * len(indices)
        scheduler.step()
        valid_probability = predict_raw(model, valid_images)
        valid_prediction = valid_probability.argmax(axis=1)
        macro_f1 = f1_score(valid_labels, valid_prediction, average="macro")
        accuracy = accuracy_score(valid_labels, valid_prediction)
        print(
            f"cifar56_finetune fold={fold} epoch={epoch} "
            f"loss={total_loss/len(inputs):.4f} val_acc={accuracy:.4f} "
            f"val_macro_f1={macro_f1:.4f}"
        )
        if macro_f1 > best_f1 + 1e-6:
            best_f1 = macro_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= 4:
                break
    model.load_state_dict(best_state)
    valid_probability = predict_tta(model, valid_images)
    test_probability = predict_tta(model, test_images)
    print(
        f"cifar56_finetune fold={fold} best_epoch={best_epoch} "
        f"tta_f1={f1_score(valid_labels, valid_probability.argmax(axis=1), average='macro'):.4f} "
        f"seconds={time.perf_counter()-started:.1f}"
    )
    return (
        valid_probability,
        test_probability,
        {
            "fold": fold,
            "best_epoch": best_epoch,
            "raw_best_macro_f1": best_f1,
            "tta_macro_f1": float(
                f1_score(valid_labels, valid_probability.argmax(axis=1), average="macro")
            ),
            "seconds": time.perf_counter() - started,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=int, default=9)
    parser.add_argument(
        "--checkpoint", default="cifar10_resnet56-187c023a.pt"
    )
    parser.add_argument("--name", default="cifar56")
    parser.add_argument("--seed", type=int, default=SEED)
    arguments = parser.parse_args()
    SEED = arguments.seed
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    train_df = pd.read_csv(PACKAGE / "train.csv", dtype={"image_id": str})
    submission_template = pd.read_csv(
        PACKAGE / "sample_submission.csv", dtype={"image_id": str}
    )
    labels = train_df["label"].to_numpy(dtype=int)
    train_images = load_images(train_df["image_id"].tolist(), "train")
    test_images = load_images(submission_template["image_id"].tolist(), "test")
    quotas = np.bincount(labels, minlength=10).tolist()
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_probability = np.zeros((len(labels), 10), dtype=np.float32)
    fold_test_probabilities = []
    fold_results = []
    for fold, (train_idx, valid_idx) in enumerate(
        splitter.split(train_images, labels), 1
    ):
        print(
            f"START cifar56_finetune fold={fold} train={len(train_idx)} valid={len(valid_idx)}"
        )
        valid_probability, test_probability, result = train_fold(
            fold,
            train_images[train_idx],
            labels[train_idx],
            train_images[valid_idx],
            labels[valid_idx],
            test_images,
            arguments.blocks,
            arguments.checkpoint,
        )
        oof_probability[valid_idx] = valid_probability
        fold_test_probabilities.append(test_probability)
        fold_results.append(result)
    test_probability = np.mean(fold_test_probabilities, axis=0)
    raw_prediction = oof_probability.argmax(axis=1)
    quota_prediction = quota_predict(oof_probability, quotas)
    result = {
        "model": f"cifar10_{arguments.name}_finetune_tta4",
        "accuracy": float(accuracy_score(labels, raw_prediction)),
        "macro_f1": float(f1_score(labels, raw_prediction, average="macro")),
        "quota_accuracy": float(accuracy_score(labels, quota_prediction)),
        "quota_macro_f1": float(
            f1_score(labels, quota_prediction, average="macro")
        ),
        "folds": fold_results,
        "test_prediction_counts": np.bincount(
            test_probability.argmax(axis=1), minlength=10
        ).tolist(),
    }
    (LOGS / f"{arguments.name}_finetune.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        OUT / f"{arguments.name}_finetune_probabilities.npz",
        labels=labels,
        oof_probability=oof_probability,
        test_probability=test_probability,
    )
    print("RESULT")
    print(json.dumps(result, ensure_ascii=False, indent=2))

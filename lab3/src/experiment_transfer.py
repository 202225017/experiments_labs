from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import keras
from keras import layers
from keras.applications import MobileNetV2


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "student_package"
OUT = ROOT / "outputs"
ASSETS = OUT / "assets"
LOGS = OUT / "logs"
SEED = 20261123
INPUT_SIZE = 96
VIEWS_PER_IMAGE = 6


def load_images(ids: list[str], split: str) -> np.ndarray:
    images = []
    for image_id in ids:
        with Image.open(PACKAGE / split / f"{image_id}.png") as image:
            rgb = np.asarray(image.convert("RGB"))
        images.append(cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_CUBIC))
    return np.stack(images).astype(np.float32)


def augment_view(image: np.ndarray, view: int, rng: np.random.Generator) -> np.ndarray:
    if view == 0:
        return image
    if view == 1:
        return np.ascontiguousarray(image[:, ::-1])

    result = image.copy()
    if view == 2:
        max_shift = 3.0
        matrix = np.array(
            [
                [1.0, 0.0, rng.uniform(-max_shift, max_shift)],
                [0.0, 1.0, rng.uniform(-max_shift, max_shift)],
            ],
            dtype=np.float32,
        )
        return cv2.warpAffine(
            result,
            matrix,
            (INPUT_SIZE, INPUT_SIZE),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
    if view == 3:
        factor = rng.uniform(0.88, 1.12)
        offset = rng.uniform(-12.0, 12.0)
        return np.clip(result * factor + offset, 0.0, 255.0)
    if view == 4:
        angle = rng.uniform(-7.0, 7.0)
        matrix = cv2.getRotationMatrix2D((INPUT_SIZE / 2, INPUT_SIZE / 2), angle, 1.0)
        return cv2.warpAffine(
            result,
            matrix,
            (INPUT_SIZE, INPUT_SIZE),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
    if view == 5:
        flipped = np.ascontiguousarray(result[:, ::-1])
        factor = rng.uniform(0.9, 1.1)
        offset = rng.uniform(-9.0, 9.0)
        return np.clip(flipped * factor + offset, 0.0, 255.0)
    raise ValueError(view)


def build_feature_extractor():
    base = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(INPUT_SIZE, INPUT_SIZE, 3),
    )
    base.trainable = False
    model = keras.Sequential(
        [
            base,
            layers.GlobalAveragePooling2D(name="global_pool"),
            layers.LayerNormalization(name="feature_norm"),
        ],
        name="mobilenetv2_96_frozen_features",
    )
    return model


def extract_features(images: np.ndarray, extractor, views: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    expanded = []
    source_indices = []
    for index, image in enumerate(images):
        for view in range(views):
            expanded.append(augment_view(image, view, rng))
            source_indices.append(index)
    expanded_array = np.asarray(expanded, dtype=np.float32)
    expanded_array = keras.applications.mobilenet_v2.preprocess_input(expanded_array)
    features = extractor.predict(expanded_array, batch_size=64, verbose=0)
    return features.astype(np.float32), np.asarray(source_indices)


def tta_probabilities(model, valid_features: np.ndarray) -> np.ndarray:
    original = model.predict_proba(valid_features[:, 0, :])
    flipped = model.predict_proba(valid_features[:, 1, :])
    return (original + flipped) / 2.0


def evaluate_logistic(
    name: str,
    train_features: np.ndarray,
    source_indices: np.ndarray,
    valid_features: np.ndarray,
    labels: np.ndarray,
    c_value: float,
) -> tuple[dict, np.ndarray, np.ndarray]:
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.full(len(labels), -1, dtype=int)
    probabilities = np.zeros((len(labels), 10), dtype=np.float32)
    fold_rows = []
    started = time.perf_counter()
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(valid_features[:, 0, :], labels), 1):
        expanded_train_idx = np.flatnonzero(np.isin(source_indices, train_idx))
        classifier = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=c_value,
                class_weight="balanced",
                max_iter=3000,
                random_state=SEED,
            ),
        )
        classifier.fit(
            train_features[expanded_train_idx],
            labels[source_indices[expanded_train_idx]],
        )
        fold_prob = tta_probabilities(classifier, valid_features[valid_idx])
        fold_pred = fold_prob.argmax(axis=1)
        probabilities[valid_idx] = fold_prob
        oof[valid_idx] = fold_pred
        fold_rows.append(
            {
                "fold": fold,
                "accuracy": accuracy_score(labels[valid_idx], fold_pred),
                "macro_f1": f1_score(labels[valid_idx], fold_pred, average="macro"),
            }
        )
        print(
            f"{name} fold={fold} acc={fold_rows[-1]['accuracy']:.4f} "
            f"f1={fold_rows[-1]['macro_f1']:.4f}"
        )
    assert (oof >= 0).all()
    elapsed = time.perf_counter() - started
    result = {
        "model": name,
        "C": c_value,
        "accuracy": float(accuracy_score(labels, oof)),
        "macro_f1": float(f1_score(labels, oof, average="macro")),
        "elapsed_seconds": float(elapsed),
        "folds": fold_rows,
        "classification_report": classification_report(
            labels, oof, labels=list(range(10)), output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(labels, oof, labels=list(range(10))).tolist(),
    }
    print(
        f"{name} OOF accuracy={result['accuracy']:.4f} "
        f"macro_f1={result['macro_f1']:.4f} elapsed={elapsed:.2f}s"
    )
    return result, oof, probabilities


def save_confusion(result: dict, labels: np.ndarray, name: str) -> None:
    cm = np.asarray(result["confusion_matrix"])
    fig, axis = plt.subplots(figsize=(7.2, 6.2))
    image = axis.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set(
        xticks=np.arange(10),
        yticks=np.arange(10),
        xlabel="Predicted label",
        ylabel="True label",
        title=f"{name}: OOF confusion matrix (Macro-F1={result['macro_f1']:.4f})",
    )
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            axis.text(
                col,
                row,
                str(cm[row, col]),
                ha="center",
                va="center",
                color="white" if cm[row, col] > cm.max() / 2 else "black",
                fontsize=8,
            )
    plt.tight_layout()
    plt.savefig(ASSETS / f"confusion_{name}.png", dpi=180)
    plt.close()


if __name__ == "__main__":
    keras.utils.set_random_seed(SEED)
    ASSETS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(PACKAGE / "train.csv", dtype={"image_id": str})
    labels = train_df["label"].to_numpy(dtype=int)
    images = load_images(train_df["image_id"].tolist(), "train")

    extractor = build_feature_extractor()
    print(f"feature_extractor_parameters={extractor.count_params()}")
    started = time.perf_counter()
    features, source_indices = extract_features(images, extractor, VIEWS_PER_IMAGE)
    valid_features = features.reshape(
        len(images), VIEWS_PER_IMAGE, features.shape[-1]
    )[:, :2, :]
    print(
        f"features_shape={features.shape} extraction_seconds={time.perf_counter()-started:.2f}"
    )
    np.savez_compressed(
        OUT / "mobilenetv2_features.npz",
        train_features=features,
        source_indices=source_indices,
        valid_features=valid_features,
        labels=labels,
    )

    results = []
    best = None
    for c_value in [0.03, 0.1, 0.3, 1.0, 3.0]:
        name = f"v2_mobilenetv2_linear_C{c_value:g}"
        result, oof, probabilities = evaluate_logistic(
            name,
            features,
            source_indices,
            valid_features,
            labels,
            c_value,
        )
        results.append(result)
        if best is None or result["macro_f1"] > best[0]["macro_f1"]:
            best = (result, oof, probabilities)
    summary = pd.DataFrame(
        [
            {
                "model": item["model"],
                "accuracy": item["accuracy"],
                "macro_f1": item["macro_f1"],
                "elapsed_seconds": item["elapsed_seconds"],
            }
            for item in results
        ]
    ).sort_values("macro_f1", ascending=False)
    summary.to_csv(OUT / "transfer_linear_summary.csv", index=False)
    best_result, best_oof, best_probabilities = best
    (LOGS / "v2_transfer_linear_best.json").write_text(
        json.dumps(best_result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "image_id": train_df["image_id"],
            "label": labels,
            "prediction": best_oof,
            "probability": best_probabilities.max(axis=1),
        }
    ).to_csv(OUT / "v2_transfer_linear_oof.csv", index=False)
    save_confusion(best_result, labels, "v2_mobilenetv2_linear")
    print("SUMMARY")
    print(summary.to_string(index=False))

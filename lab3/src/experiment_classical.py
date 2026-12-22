from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from skimage.feature import hog


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "student_package"
OUT = ROOT / "outputs"
ASSETS = OUT / "assets"
LOGS = OUT / "logs"
SEED = 20261123


def load_images(ids: list[str], split: str) -> np.ndarray:
    images = []
    for image_id in ids:
        with Image.open(PACKAGE / split / f"{image_id}.png") as image:
            images.append(np.asarray(image.convert("RGB"), dtype=np.float32))
    return np.stack(images)


def hog_color_features(images: np.ndarray) -> np.ndarray:
    features = []
    for image in images:
        rgb = image.astype(np.uint8)
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        hog_value = hog(
            gray,
            orientations=9,
            pixels_per_cell=(4, 4),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True,
        )
        color_parts = []
        for channel in range(3):
            hist, _ = np.histogram(rgb[:, :, channel], bins=16, range=(0, 256))
            color_parts.append(hist.astype(np.float32) / hist.sum())
        for row in range(0, 32, 8):
            for col in range(0, 32, 8):
                patch = image[row : row + 8, col : col + 8]
                color_parts.append(patch.reshape(-1, 3).mean(axis=0))
                color_parts.append(patch.reshape(-1, 3).std(axis=0))
        features.append(np.concatenate([hog_value, *color_parts]))
    return np.asarray(features, dtype=np.float32)


def evaluate_model(name, model, features, labels, output_name) -> dict:
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.full(len(labels), -1, dtype=int)
    fold_rows = []
    started = time.perf_counter()
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(features, labels), 1):
        estimator = clone(model)
        estimator.fit(features[train_idx], labels[train_idx])
        pred = estimator.predict(features[valid_idx])
        oof[valid_idx] = pred
        fold_rows.append(
            {
                "fold": fold,
                "n_train": len(train_idx),
                "n_valid": len(valid_idx),
                "accuracy": accuracy_score(labels[valid_idx], pred),
                "macro_f1": f1_score(labels[valid_idx], pred, average="macro"),
            }
        )
        print(
            f"{name} fold={fold} n_train={len(train_idx)} "
            f"acc={fold_rows[-1]['accuracy']:.4f} f1={fold_rows[-1]['macro_f1']:.4f}"
        )
    elapsed = time.perf_counter() - started
    assert (oof >= 0).all()
    labels_present = sorted(np.unique(labels).tolist())
    result = {
        "model": name,
        "accuracy": float(accuracy_score(labels, oof)),
        "macro_f1": float(f1_score(labels, oof, average="macro")),
        "elapsed_seconds": float(elapsed),
        "folds": fold_rows,
        "classification_report": classification_report(
            labels,
            oof,
            labels=labels_present,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(labels, oof, labels=labels_present).tolist(),
    }
    print(
        f"{name} OOF accuracy={result['accuracy']:.4f} "
        f"macro_f1={result['macro_f1']:.4f} elapsed={elapsed:.2f}s"
    )
    (LOGS / f"{output_name}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "image_id": train_df["image_id"],
            "label": labels,
            "prediction": oof,
        }
    ).to_csv(OUT / f"{output_name}_oof.csv", index=False)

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
    plt.savefig(ASSETS / f"confusion_{output_name}.png", dpi=180)
    plt.close()
    return result


if __name__ == "__main__":
    ASSETS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(PACKAGE / "train.csv", dtype={"image_id": str})
    labels = train_df["label"].to_numpy(dtype=int)
    images = load_images(train_df["image_id"].tolist(), "train")
    raw = images.reshape(len(images), -1) / 255.0

    print("FEATURE_BUILD")
    print(f"raw_shape={raw.shape}")
    engineered = hog_color_features(images)
    print(f"hog_color_shape={engineered.shape}")

    results = []
    results.append(
        evaluate_model(
            "v0_pixel_rbf_svm",
            make_pipeline(
                StandardScaler(),
                SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced"),
            ),
            raw,
            labels,
            "v0_pixel_rbf_svm",
        )
    )
    results.append(
        evaluate_model(
            "v1_hog_color_svm",
            make_pipeline(
                StandardScaler(),
                SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced"),
            ),
            engineered,
            labels,
            "v1_hog_color_svm",
        )
    )
    results.append(
        evaluate_model(
            "v1b_hog_color_rf",
            RandomForestClassifier(
                n_estimators=700,
                max_features="sqrt",
                min_samples_leaf=1,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=SEED,
            ),
            engineered,
            labels,
            "v1b_hog_color_rf",
        )
    )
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
    summary.to_csv(OUT / "classical_summary.csv", index=False)
    print("SUMMARY")
    print(summary.to_string(index=False))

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
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight

import keras
from keras import layers
from keras.applications import MobileNetV2


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "student_package"
OUT = ROOT / "outputs"
ASSETS = OUT / "assets"
LOGS = OUT / "logs"
CHECKPOINTS = OUT / "checkpoints"
SEED = 20261123
INPUT_SIZE = 96


def load_images(ids: list[str], split: str) -> np.ndarray:
    images = []
    for image_id in ids:
        with Image.open(PACKAGE / split / f"{image_id}.png") as image:
            rgb = np.asarray(image.convert("RGB"))
        images.append(cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_CUBIC))
    return np.stack(images).astype(np.float32)


def build_model() -> tuple[keras.Model, keras.Model]:
    base = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(INPUT_SIZE, INPUT_SIZE, 3),
        name="mobilenetv2_backbone",
    )
    base.trainable = False
    inputs = keras.Input(shape=(INPUT_SIZE, INPUT_SIZE, 3), name="image")
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenet_preprocess")(inputs)
    x = layers.RandomFlip("horizontal", name="random_flip")(x)
    x = layers.RandomRotation(0.035, fill_mode="reflect", name="random_rotation")(x)
    x = layers.RandomTranslation(
        0.06, 0.06, fill_mode="reflect", name="random_translation"
    )(x)
    x = layers.RandomZoom(0.06, fill_mode="reflect", name="random_zoom")(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = layers.Dropout(0.30, name="head_dropout")(x)
    x = layers.Dense(128, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.20, name="classifier_dropout")(x)
    outputs = layers.Dense(10, activation="softmax", name="class_probabilities")(x)
    return keras.Model(inputs, outputs, name="mobilenetv2_finetune"), base


def train_fold(
    fold: int,
    train_images: np.ndarray,
    train_labels: np.ndarray,
    valid_images: np.ndarray,
    valid_labels: np.ndarray,
    class_weight: dict[int, float],
) -> dict:
    model, base = build_model()
    head_checkpoint = CHECKPOINTS / f"fold{fold}_stage1.weights.h5"
    finetune_checkpoint = CHECKPOINTS / f"fold{fold}_stage2.weights.h5"
    class_count = len(np.unique(train_labels))
    train_one_hot = keras.utils.to_categorical(train_labels, num_classes=10)
    valid_one_hot = keras.utils.to_categorical(valid_labels, num_classes=10)
    train_sample_weight = np.asarray(
        [class_weight[int(label)] for label in train_labels], dtype=np.float32
    )

    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4),
        loss=keras.losses.CategoricalCrossentropy(),
        metrics=[
            keras.metrics.CategoricalAccuracy(name="accuracy"),
            keras.metrics.F1Score(average="macro", threshold=None, name="macro_f1"),
        ],
    )
    started = time.perf_counter()
    history1 = model.fit(
        train_images,
        train_one_hot,
        validation_data=(valid_images, valid_one_hot),
        epochs=25,
        batch_size=32,
        sample_weight=train_sample_weight,
        callbacks=[
            keras.callbacks.ModelCheckpoint(
                head_checkpoint,
                monitor="val_macro_f1",
                mode="max",
                save_best_only=True,
                save_weights_only=True,
            ),
            keras.callbacks.EarlyStopping(
                monitor="val_macro_f1",
                mode="max",
                patience=8,
                restore_best_weights=True,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5
            ),
        ],
        verbose=2,
    )
    if head_checkpoint.exists():
        model.load_weights(head_checkpoint)
    stage1_seconds = time.perf_counter() - started

    for layer in base.layers[-36:]:
        if not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True
    trainable_parameters = int(
        sum(np.prod(weight.shape) for weight in model.trainable_weights)
    )
    print(f"v3_fold{fold} unfrozen_trainable_parameters={trainable_parameters}")

    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=8e-5, weight_decay=2e-4),
        loss=keras.losses.CategoricalCrossentropy(),
        metrics=[
            keras.metrics.CategoricalAccuracy(name="accuracy"),
            keras.metrics.F1Score(average="macro", threshold=None, name="macro_f1"),
        ],
    )
    started = time.perf_counter()
    history2 = model.fit(
        train_images,
        train_one_hot,
        validation_data=(valid_images, valid_one_hot),
        epochs=25,
        batch_size=32,
        sample_weight=train_sample_weight,
        callbacks=[
            keras.callbacks.ModelCheckpoint(
                finetune_checkpoint,
                monitor="val_macro_f1",
                mode="max",
                save_best_only=True,
                save_weights_only=True,
            ),
            keras.callbacks.EarlyStopping(
                monitor="val_macro_f1",
                mode="max",
                patience=8,
                restore_best_weights=True,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
            ),
        ],
        verbose=2,
    )
    if finetune_checkpoint.exists():
        model.load_weights(finetune_checkpoint)
    stage2_seconds = time.perf_counter() - started

    original_prob = model.predict(valid_images, batch_size=96, verbose=0)
    flipped_prob = model.predict(valid_images[:, :, ::-1, :], batch_size=96, verbose=0)
    probabilities = (original_prob + flipped_prob) / 2.0
    predictions = probabilities.argmax(axis=1)
    result = {
        "fold": fold,
        "n_train": int(len(train_images)),
        "n_valid": int(len(valid_images)),
        "train_label_counts": np.bincount(train_labels, minlength=class_count).tolist(),
        "valid_label_counts": np.bincount(valid_labels, minlength=class_count).tolist(),
        "stage1_seconds": stage1_seconds,
        "stage2_seconds": stage2_seconds,
        "trainable_parameters_after_unfreeze": trainable_parameters,
        "stage1_history": history1.history,
        "stage2_history": history2.history,
        "stage1_best_macro_f1": float(
            np.nanmax(history1.history.get("val_macro_f1", [np.nan]))
        ),
        "stage2_best_macro_f1": float(
            np.nanmax(history2.history.get("val_macro_f1", [np.nan]))
        ),
        "accuracy": float(accuracy_score(valid_labels, predictions)),
        "macro_f1": float(f1_score(valid_labels, predictions, average="macro")),
        "checkpoint": str(finetune_checkpoint),
    }
    print(
        f"v3_fold{fold} final acc={result['accuracy']:.4f} "
        f"macro_f1={result['macro_f1']:.4f} "
        f"seconds={stage1_seconds+stage2_seconds:.1f}"
    )
    return {
        "result": result,
        "predictions": predictions,
        "probabilities": probabilities,
    }


def save_confusion(labels, oof, name):
    cm = confusion_matrix(labels, oof, labels=list(range(10)))
    fig, axis = plt.subplots(figsize=(7.2, 6.2))
    image = axis.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set(
        xticks=np.arange(10),
        yticks=np.arange(10),
        xlabel="Predicted label",
        ylabel="True label",
        title=f"{name}: OOF confusion matrix (Macro-F1={f1_score(labels, oof, average='macro'):.4f})",
    )
    for row in range(10):
        for col in range(10):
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
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(PACKAGE / "train.csv", dtype={"image_id": str})
    labels = train_df["label"].to_numpy(dtype=int)
    images = load_images(train_df["image_id"].tolist(), "train")
    class_values = np.unique(labels)
    weights = compute_class_weight("balanced", classes=class_values, y=labels)
    class_weight = {int(c): float(w) for c, w in zip(class_values, weights)}
    print(f"class_weight={class_weight}")

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.full(len(labels), -1, dtype=int)
    probabilities = np.zeros((len(labels), 10), dtype=np.float32)
    fold_results = []
    started = time.perf_counter()
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(images, labels), 1):
        print(
            f"START v3_fold{fold} train={len(train_idx)} valid={len(valid_idx)} "
            f"valid_counts={np.bincount(labels[valid_idx], minlength=10).tolist()}"
        )
        fold_output = train_fold(
            fold,
            images[train_idx],
            labels[train_idx],
            images[valid_idx],
            labels[valid_idx],
            class_weight,
        )
        oof[valid_idx] = fold_output["predictions"]
        probabilities[valid_idx] = fold_output["probabilities"]
        fold_results.append(fold_output["result"])
    elapsed = time.perf_counter() - started
    assert (oof >= 0).all()
    result = {
        "model": "v3_mobilenetv2_finetune_balanced",
        "accuracy": float(accuracy_score(labels, oof)),
        "macro_f1": float(f1_score(labels, oof, average="macro")),
        "elapsed_seconds": float(elapsed),
        "class_weight": class_weight,
        "folds": fold_results,
        "classification_report": classification_report(
            labels, oof, labels=list(range(10)), output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(labels, oof, labels=list(range(10))).tolist(),
    }
    (LOGS / "v3_finetune.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "image_id": train_df["image_id"],
            "label": labels,
            "prediction": oof,
            "probability": probabilities.max(axis=1),
        }
    ).to_csv(OUT / "v3_finetune_oof.csv", index=False)
    np.savez_compressed(
        OUT / "v3_finetune_probabilities.npz",
        labels=labels,
        probabilities=probabilities,
        predictions=oof,
    )
    save_confusion(labels, oof, "v3_mobilenetv2_finetune")
    print(
        f"V3 FINAL OOF accuracy={result['accuracy']:.4f} "
        f"macro_f1={result['macro_f1']:.4f} elapsed={elapsed:.1f}s"
    )

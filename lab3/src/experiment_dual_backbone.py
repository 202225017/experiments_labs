from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import keras
from keras import layers
from keras.applications import EfficientNetB0

from experiment_ensemble_features import quota_predict
from experiment_transfer import SEED, augment_view


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "student_package"
OUT = ROOT / "outputs"
LOGS = OUT / "logs"
INPUT_SIZE = 96
VIEWS_PER_IMAGE = 6


def load_images(ids: list[str]) -> np.ndarray:
    images = []
    for image_id in ids:
        with Image.open(PACKAGE / "train" / f"{image_id}.png") as image:
            rgb = np.asarray(image.convert("RGB"))
        images.append(cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_CUBIC))
    return np.stack(images).astype(np.float32)


def build_efficientnet_features() -> keras.Model:
    base = EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(INPUT_SIZE, INPUT_SIZE, 3),
    )
    base.trainable = False
    model = keras.Sequential(
        [
            base,
            layers.GlobalAveragePooling2D(),
            layers.LayerNormalization(),
        ],
        name="efficientnetb0_96_frozen_features",
    )
    return model


def extract_features(images: np.ndarray, extractor) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    expanded = []
    source_indices = []
    for index, image in enumerate(images):
        for view in range(VIEWS_PER_IMAGE):
            expanded.append(augment_view(image, view, rng))
            source_indices.append(index)
    expanded_array = np.asarray(expanded, dtype=np.float32)
    features = extractor.predict(expanded_array, batch_size=64, verbose=0)
    return features.astype(np.float32), np.asarray(source_indices)


def evaluate_probability(name, probability, labels, quotas):
    prediction = probability.argmax(axis=1)
    quota_prediction = quota_predict(probability, quotas)
    result = {
        "model": name,
        "accuracy": float(accuracy_score(labels, prediction)),
        "macro_f1": float(f1_score(labels, prediction, average="macro")),
        "quota_accuracy": float(accuracy_score(labels, quota_prediction)),
        "quota_macro_f1": float(f1_score(labels, quota_prediction, average="macro")),
        "classification_report": classification_report(
            labels, prediction, labels=list(range(10)), output_dict=True, zero_division=0
        ),
        "quota_classification_report": classification_report(
            labels,
            quota_prediction,
            labels=list(range(10)),
            output_dict=True,
            zero_division=0,
        ),
    }
    print(
        f"{name} acc={result['accuracy']:.4f} f1={result['macro_f1']:.4f} | "
        f"quota acc={result['quota_accuracy']:.4f} f1={result['quota_macro_f1']:.4f}"
    )
    return result


def cross_validated_logistic(
    name,
    features,
    source_indices,
    valid_features,
    labels,
    c_value,
):
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    probability = np.zeros((len(labels), 10), dtype=np.float32)
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(valid_features[:, 0], labels), 1):
        expanded_train_idx = np.flatnonzero(np.isin(source_indices, train_idx))
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=c_value,
                class_weight="balanced",
                max_iter=3000,
                random_state=SEED,
            ),
        )
        model.fit(features[expanded_train_idx], labels[source_indices[expanded_train_idx]])
        probability[valid_idx] = (
            model.predict_proba(valid_features[valid_idx, 0])
            + model.predict_proba(valid_features[valid_idx, 1])
        ) / 2.0
        print(f"{name} fold={fold} complete")
    return probability


if __name__ == "__main__":
    keras.utils.set_random_seed(SEED)
    LOGS.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(PACKAGE / "train.csv", dtype={"image_id": str})
    labels = train_df["label"].to_numpy(dtype=int)
    quotas = np.bincount(labels, minlength=10).tolist()
    images = load_images(train_df["image_id"].tolist())

    started = time.perf_counter()
    extractor = build_efficientnet_features()
    efficient_features, source_indices = extract_features(images, extractor)
    print(
        f"efficientnet_features_shape={efficient_features.shape} "
        f"seconds={time.perf_counter()-started:.2f}"
    )
    efficient_valid = efficient_features.reshape(
        len(images), VIEWS_PER_IMAGE, efficient_features.shape[-1]
    )[:, :2]
    np.savez_compressed(
        OUT / "efficientnetb0_features.npz",
        train_features=efficient_features,
        source_indices=source_indices,
        valid_features=efficient_valid,
        labels=labels,
    )

    mobile = np.load(OUT / "mobilenetv2_features.npz")
    mobile_features = mobile["train_features"]
    mobile_valid = mobile["valid_features"]
    assert np.array_equal(source_indices, mobile["source_indices"])

    feature_sets = {
        "efficientnet": (efficient_features, efficient_valid),
        "concat_mobile_efficient": (
            np.concatenate([mobile_features, efficient_features], axis=1),
            np.concatenate([mobile_valid, efficient_valid], axis=2),
        ),
    }
    probability_bank = {}
    results = []
    for feature_name, (train_features, valid_features) in feature_sets.items():
        for c_value in [0.03, 0.1, 0.3]:
            model_name = f"{feature_name}_logistic_C{c_value:g}"
            probability = cross_validated_logistic(
                model_name,
                train_features,
                source_indices,
                valid_features,
                labels,
                c_value,
            )
            probability_bank[model_name] = probability
            result = evaluate_probability(model_name, probability, labels, quotas)
            results.append(result)
            (LOGS / f"{model_name}.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    # Late fusion uses independently trained feature classifiers and is therefore
    # evaluated from strictly out-of-fold probabilities.
    for alpha in [0.3, 0.5, 0.7]:
        name = f"late_mobile_efficient_alpha{alpha:g}"
        probability = (
            alpha * probability_bank["efficientnet_logistic_C0.1"]
            + (1.0 - alpha) * probability_bank["concat_mobile_efficient_logistic_C0.1"]
        )
        probability_bank[name] = probability
        result = evaluate_probability(name, probability, labels, quotas)
        results.append(result)
        (LOGS / f"{name}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    np.savez_compressed(
        OUT / "dual_backbone_probabilities.npz",
        labels=labels,
        **probability_bank,
    )
    summary = pd.DataFrame(
        [
            {
                "model": result["model"],
                "accuracy": result["accuracy"],
                "macro_f1": result["macro_f1"],
                "quota_accuracy": result["quota_accuracy"],
                "quota_macro_f1": result["quota_macro_f1"],
            }
            for result in results
        ]
    ).sort_values("macro_f1", ascending=False)
    summary.to_csv(OUT / "dual_backbone_summary.csv", index=False)
    print("SUMMARY")
    print(summary.to_string(index=False))

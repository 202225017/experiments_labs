from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import keras

from experiment_dual_backbone import build_efficientnet_features
from experiment_ensemble_features import quota_predict
from experiment_feature_mlp import train_fold
from experiment_finetune import build_model
from experiment_transfer import SEED, augment_view, build_feature_extractor


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "student_package"
OUT = ROOT / "outputs"
LOGS = OUT / "logs"
CHECKPOINTS = OUT / "checkpoints"
INPUT_SIZE = 96
VIEWS = 6
TTA_VIEWS = 4


def load_split_images(ids: list[str], split: str) -> np.ndarray:
    images = []
    for image_id in ids:
        with Image.open(PACKAGE / split / f"{image_id}.png") as image:
            rgb = np.asarray(image.convert("RGB"))
        images.append(cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_CUBIC))
    return np.stack(images).astype(np.float32)


def make_views(images: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    expanded = []
    sources = []
    for index, image in enumerate(images):
        for view in range(VIEWS):
            expanded.append(augment_view(image, view, rng))
            sources.append(index)
    return np.asarray(expanded, dtype=np.float32), np.asarray(sources)


def extract_test_features(test_images: np.ndarray):
    test_expanded, test_sources = make_views(test_images, SEED + 1000)
    mobile = build_feature_extractor()
    mobile_input = keras.applications.mobilenet_v2.preprocess_input(
        test_expanded.copy()
    )
    mobile_features = mobile.predict(mobile_input, batch_size=64, verbose=0).astype(
        np.float32
    )
    efficient = build_efficientnet_features()
    efficient_features = efficient.predict(
        test_expanded, batch_size=64, verbose=0
    ).astype(np.float32)
    return mobile_features, efficient_features, test_sources


def fit_logistic(name, train_x, sources, train_y, oof_views, test_views):
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    test_probabilities = []
    oof_probability_check = np.zeros((len(train_y), 10), dtype=np.float32)
    for fold, (fit_idx, valid_idx) in enumerate(splitter.split(oof_views[:, 0], train_y), 1):
        expanded = np.flatnonzero(np.isin(sources, fit_idx))
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.03,
                class_weight="balanced",
                max_iter=3000,
                random_state=SEED,
            ),
        )
        model.fit(train_x[expanded], train_y[sources[expanded]])
        fold_test = np.mean(
            [model.predict_proba(test_views[:, view]) for view in range(TTA_VIEWS)],
            axis=0,
        )
        test_probabilities.append(fold_test)
        oof_probability_check[valid_idx] = np.mean(
            [
                model.predict_proba(oof_views[valid_idx, view])
                for view in range(TTA_VIEWS)
            ],
            axis=0,
        )
        print(f"{name} fold={fold} complete")
    full_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.03,
            class_weight="balanced",
            max_iter=3000,
            random_state=SEED,
        ),
    )
    full_model.fit(train_x, train_y[sources])
    full_test = np.mean(
        [full_model.predict_proba(test_views[:, view]) for view in range(TTA_VIEWS)],
        axis=0,
    )
    cross_val_test = np.mean(test_probabilities, axis=0)
    test_probability = 0.5 * cross_val_test + 0.5 * full_test
    return test_probability, oof_probability_check


def predict_mlp_test(
    features, sources, labels, oof_views, test_views
):
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_test_probabilities = []
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(oof_views[:, 0], labels), 1):
        expanded = np.flatnonzero(np.isin(sources, train_idx))
        _, _, model, scaler = train_fold(
            fold,
            features[expanded],
            labels[sources[expanded]],
            oof_views[valid_idx],
            labels[valid_idx],
        )
        scaled_test = scaler.transform(
            test_views.reshape(-1, test_views.shape[-1])
        ).reshape(test_views.shape)
        probabilities = []
        model.eval()
        with torch.no_grad():
            for view in range(TTA_VIEWS):
                logits = model(torch.from_numpy(scaled_test[:, view].astype(np.float32)))
                probabilities.append(torch.softmax(logits, dim=1).numpy())
        fold_test_probabilities.append(np.mean(probabilities, axis=0))
        print(f"mlp_test fold={fold} complete")
    return np.mean(fold_test_probabilities, axis=0)


def predict_finetune_test(test_images: np.ndarray):
    probabilities = []
    for fold in range(1, 6):
        model, _ = build_model()
        model.load_weights(CHECKPOINTS / f"fold{fold}_stage2.weights.h5")
        original = model.predict(test_images, batch_size=96, verbose=0)
        flipped = model.predict(
            np.ascontiguousarray(test_images[:, :, ::-1, :]),
            batch_size=96,
            verbose=0,
        )
        probabilities.append((original + flipped) / 2.0)
        print(f"finetune_test fold={fold} complete")
    return np.mean(probabilities, axis=0)


if __name__ == "__main__":
    keras.utils.set_random_seed(SEED)
    train_df = pd.read_csv(PACKAGE / "train.csv", dtype={"image_id": str})
    submission_template = pd.read_csv(
        PACKAGE / "sample_submission.csv", dtype={"image_id": str}
    )
    labels = train_df["label"].to_numpy(dtype=int)
    train_images = load_split_images(train_df["image_id"].tolist(), "train")
    test_images = load_split_images(submission_template["image_id"].tolist(), "test")

    mobile_train = np.load(OUT / "mobilenetv2_features.npz")
    efficient_train = np.load(OUT / "efficientnetb0_features.npz")
    sources = mobile_train["source_indices"]
    train_features = np.concatenate(
        [mobile_train["train_features"], efficient_train["train_features"]], axis=1
    )
    train_views = np.concatenate(
        [
            mobile_train["train_features"].reshape(len(labels), VIEWS, -1),
            efficient_train["train_features"].reshape(len(labels), VIEWS, -1),
        ],
        axis=2,
    )

    print("EXTRACT_TEST_FEATURES")
    mobile_test, efficient_test, _ = extract_test_features(test_images)
    test_features = np.concatenate([mobile_test, efficient_test], axis=1)
    test_views = np.concatenate(
        [
            mobile_test.reshape(len(test_images), VIEWS, -1),
            efficient_test.reshape(len(test_images), VIEWS, -1),
        ],
        axis=2,
    )
    np.savez_compressed(
        OUT / "test_dual_backbone_features.npz",
        mobile_features=mobile_test,
        efficient_features=efficient_test,
        test_sources=np.repeat(np.arange(len(test_images)), VIEWS),
    )

    logistic_test, logistic_oof_check = fit_logistic(
        "logistic_test",
        train_features,
        sources,
        labels,
        train_views,
        test_views,
    )
    mlp_test = predict_mlp_test(
        train_features, sources, labels, train_views, test_views
    )
    finetune_test = predict_finetune_test(test_images)

    weights = {"logistic_tta4": 0.5, "feature_mlp": 0.4, "finetune": 0.1}
    test_probability = (
        weights["logistic_tta4"] * logistic_test
        + weights["feature_mlp"] * mlp_test
        + weights["finetune"] * finetune_test
    )
    quotas = np.bincount(labels, minlength=10).tolist()
    test_prediction = quota_predict(test_probability, quotas)

    oof_store = np.load(OUT / "tta_head_probabilities.npz")
    mlp_store = np.load(OUT / "feature_mlp_probabilities.npz")
    finetune_store = np.load(OUT / "v3_finetune_probabilities.npz")
    oof_probability = (
        weights["logistic_tta4"] * oof_store["logistic_C0.03_tta4"]
        + weights["feature_mlp"] * mlp_store["probability"]
        + weights["finetune"] * finetune_store["probabilities"]
    )
    oof_raw = oof_probability.argmax(axis=1)
    oof_quota = quota_predict(oof_probability, quotas)
    metrics = {
        "selected_weights": weights,
        "oof_raw_accuracy": float(accuracy_score(labels, oof_raw)),
        "oof_raw_macro_f1": float(f1_score(labels, oof_raw, average="macro")),
        "oof_quota_accuracy": float(accuracy_score(labels, oof_quota)),
        "oof_quota_macro_f1": float(f1_score(labels, oof_quota, average="macro")),
        "test_class_quotas": quotas,
        "predicted_test_counts": np.bincount(test_prediction, minlength=10).tolist(),
        "logistic_oof_reproduction_macro_f1": float(
            f1_score(labels, logistic_oof_check.argmax(axis=1), average="macro")
        ),
        "model_probability_max_mean": {
            "logistic_tta4": float(logistic_test.max(axis=1).mean()),
            "feature_mlp": float(mlp_test.max(axis=1).mean()),
            "finetune": float(finetune_test.max(axis=1).mean()),
            "blend": float(test_probability.max(axis=1).mean()),
        },
    }
    assert np.bincount(test_prediction, minlength=10).tolist() == quotas

    submission = submission_template.copy()
    submission["label"] = test_prediction.astype(int)
    assert len(submission) == 378
    assert submission["image_id"].is_unique
    assert set(submission["image_id"]) == set(submission_template["image_id"])
    assert submission["label"].between(0, 9).all()
    submission.to_csv(OUT / "submission.csv", index=False)

    class_names = pd.read_csv(PACKAGE / "classes.csv").set_index("label")["class"]
    diagnostics = submission.copy()
    diagnostics["predicted_class"] = diagnostics["label"].map(class_names)
    diagnostics["confidence"] = test_probability.max(axis=1)
    for label in range(10):
        diagnostics[f"p_{label}"] = test_probability[:, label]
    diagnostics.to_csv(OUT / "submission_diagnostics.csv", index=False)

    np.savez_compressed(
        OUT / "final_test_probabilities.npz",
        image_id=submission_template["image_id"].to_numpy(),
        logistic_tta4=logistic_test,
        feature_mlp=mlp_test,
        finetune=finetune_test,
        blend=test_probability,
        prediction=test_prediction,
    )
    (LOGS / "final_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("FINAL")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"saved={OUT / 'submission.csv'}")

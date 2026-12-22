from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
LOGS = OUT / "logs"
SEED = 20261123


def quota_predict(probabilities: np.ndarray, quotas: list[int]) -> np.ndarray:
    assert sum(quotas) == len(probabilities)
    class_columns = np.concatenate(
        [np.full(count, label, dtype=int) for label, count in enumerate(quotas)]
    )
    expanded_probability = np.clip(probabilities[:, class_columns], 1e-8, 1.0)
    rows, columns = linear_sum_assignment(-np.log(expanded_probability))
    predictions = np.empty(len(probabilities), dtype=int)
    predictions[rows] = class_columns[columns]
    return predictions


def evaluate(
    name: str,
    estimator,
    train_features: np.ndarray,
    source_indices: np.ndarray,
    valid_features: np.ndarray,
    labels: np.ndarray,
    global_quotas: list[int],
) -> tuple[dict, np.ndarray, np.ndarray]:
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.full(len(labels), -1, dtype=int)
    oof_probability = np.zeros((len(labels), 10), dtype=np.float32)
    started = time.perf_counter()
    fold_metrics = []
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(valid_features[:, 0], labels), 1):
        expanded_train_idx = np.flatnonzero(np.isin(source_indices, train_idx))
        model = make_pipeline(StandardScaler(), estimator)
        model.fit(
            train_features[expanded_train_idx],
            labels[source_indices[expanded_train_idx]],
        )
        if hasattr(model, "predict_proba"):
            original_probability = model.predict_proba(valid_features[valid_idx, 0])
            flipped_probability = model.predict_proba(valid_features[valid_idx, 1])
            fold_probability = (original_probability + flipped_probability) / 2.0
        else:
            original_score = model.decision_function(valid_features[valid_idx, 0])
            flipped_score = model.decision_function(valid_features[valid_idx, 1])
            fold_probability = _softmax((original_score + flipped_score) / 2.0)
        fold_prediction = fold_probability.argmax(axis=1)
        oof_probability[valid_idx] = fold_probability
        oof[valid_idx] = fold_prediction
        fold_metrics.append(
            {
                "fold": fold,
                "accuracy": float(accuracy_score(labels[valid_idx], fold_prediction)),
                "macro_f1": float(
                    f1_score(labels[valid_idx], fold_prediction, average="macro")
                ),
            }
        )
        print(
            f"{name} fold={fold} acc={fold_metrics[-1]['accuracy']:.4f} "
            f"f1={fold_metrics[-1]['macro_f1']:.4f}"
        )
    assert (oof >= 0).all()
    quota_prediction = quota_predict(oof_probability, global_quotas)
    result = {
        "model": name,
        "accuracy": float(accuracy_score(labels, oof)),
        "macro_f1": float(f1_score(labels, oof, average="macro")),
        "quota_accuracy": float(accuracy_score(labels, quota_prediction)),
        "quota_macro_f1": float(f1_score(labels, quota_prediction, average="macro")),
        "elapsed_seconds": float(time.perf_counter() - started),
        "folds": fold_metrics,
        "classification_report": classification_report(
            labels, oof, labels=list(range(10)), output_dict=True, zero_division=0
        ),
        "quota_classification_report": classification_report(
            labels,
            quota_prediction,
            labels=list(range(10)),
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(labels, oof, labels=list(range(10))).tolist(),
        "quota_confusion_matrix": confusion_matrix(
            labels, quota_prediction, labels=list(range(10))
        ).tolist(),
    }
    print(
        f"{name} OOF acc={result['accuracy']:.4f} f1={result['macro_f1']:.4f} | "
        f"quota acc={result['quota_accuracy']:.4f} f1={result['quota_macro_f1']:.4f}"
    )
    return result, oof, oof_probability


def _softmax(values: np.ndarray) -> np.ndarray:
    values = values - values.max(axis=1, keepdims=True)
    exp_values = np.exp(values)
    return exp_values / exp_values.sum(axis=1, keepdims=True)


if __name__ == "__main__":
    LOGS.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(ROOT / "student_package" / "train.csv", dtype={"image_id": str})
    labels = train_df["label"].to_numpy(dtype=int)
    cached = np.load(OUT / "mobilenetv2_features.npz")
    features = cached["train_features"]
    source_indices = cached["source_indices"]
    valid_features = cached["valid_features"]
    global_quotas = np.bincount(labels, minlength=10).tolist()
    print(f"global_quotas={global_quotas}")

    candidates = [
        ("logistic_C0.1", LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000, random_state=SEED)),
        ("logistic_C0.3", LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000, random_state=SEED)),
        ("logistic_C1", LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000, random_state=SEED)),
        ("rbf_svm_C1", SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced")),
        ("rbf_svm_C3", SVC(C=3.0, kernel="rbf", gamma="scale", class_weight="balanced")),
        ("rbf_svm_C10", SVC(C=10.0, kernel="rbf", gamma="scale", class_weight="balanced")),
        (
            "extra_trees",
            ExtraTreesClassifier(
                n_estimators=1200,
                max_features=0.15,
                min_samples_leaf=1,
                class_weight="balanced",
                n_jobs=-1,
                random_state=SEED,
            ),
        ),
        (
            "knn_25",
            KNeighborsClassifier(n_neighbors=25, weights="distance", metric="euclidean"),
        ),
        (
            "knn_51",
            KNeighborsClassifier(n_neighbors=51, weights="distance", metric="euclidean"),
        ),
    ]
    results = []
    probability_bank = {}
    for name, estimator in candidates:
        result, oof, probability = evaluate(
            name,
            estimator,
            features,
            source_indices,
            valid_features,
            labels,
            global_quotas,
        )
        results.append(result)
        probability_bank[name] = probability
        (LOGS / f"feature_{name}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # Probability averaging is evaluated only when it is a genuine ensemble of
    # out-of-fold predictions from independently fitted classifiers.
    ensemble_specs = [
        ("ensemble_logistic_svm", ["logistic_C0.3", "rbf_svm_C3"]),
        (
            "ensemble_logistic_svm_tree",
            ["logistic_C0.3", "rbf_svm_C3", "extra_trees"],
        ),
    ]
    for name, members in ensemble_specs:
        probability = np.mean([probability_bank[member] for member in members], axis=0)
        prediction = probability.argmax(axis=1)
        quota_prediction = quota_predict(probability, global_quotas)
        result = {
            "model": name,
            "members": members,
            "accuracy": float(accuracy_score(labels, prediction)),
            "macro_f1": float(f1_score(labels, prediction, average="macro")),
            "quota_accuracy": float(accuracy_score(labels, quota_prediction)),
            "quota_macro_f1": float(
                f1_score(labels, quota_prediction, average="macro")
            ),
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
        results.append(result)
        (LOGS / f"feature_{name}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"{name} OOF acc={result['accuracy']:.4f} f1={result['macro_f1']:.4f} | "
            f"quota acc={result['quota_accuracy']:.4f} f1={result['quota_macro_f1']:.4f}"
        )
        probability_bank[name] = probability

    np.savez_compressed(
        OUT / "feature_classifier_probabilities.npz",
        labels=labels,
        **probability_bank,
    )
    summary = pd.DataFrame(
        [
            {
                "model": item["model"],
                "accuracy": item["accuracy"],
                "macro_f1": item["macro_f1"],
                "quota_accuracy": item["quota_accuracy"],
                "quota_macro_f1": item["quota_macro_f1"],
                "elapsed_seconds": item.get("elapsed_seconds", np.nan),
            }
            for item in results
        ]
    ).sort_values("quota_macro_f1", ascending=False)
    summary.to_csv(OUT / "feature_ensemble_summary.csv", index=False)
    print("SUMMARY")
    print(summary.to_string(index=False))

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from experiment_ensemble_features import quota_predict


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
LOGS = OUT / "logs"
SEED = 20261123


def softmax(scores: np.ndarray) -> np.ndarray:
    scores = scores - scores.max(axis=1, keepdims=True)
    values = np.exp(scores)
    return values / values.sum(axis=1, keepdims=True)


def fit_probability(model, train_x, train_y, valid_views):
    model.fit(train_x, train_y)
    probabilities = []
    for view in range(valid_views.shape[1]):
        if hasattr(model, "predict_proba"):
            probabilities.append(model.predict_proba(valid_views[:, view]))
        else:
            probabilities.append(softmax(model.decision_function(valid_views[:, view])))
    return np.mean(probabilities, axis=0)


def evaluate(name, estimator, features, sources, valid_views, labels, tta_views):
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    probability = np.zeros((len(labels), 10), dtype=np.float32)
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(valid_views[:, 0], labels), 1):
        expanded = np.flatnonzero(np.isin(sources, train_idx))
        model = make_pipeline(StandardScaler(), clone(estimator))
        probability[valid_idx] = fit_probability(
            model,
            features[expanded],
            labels[sources[expanded]],
            valid_views[valid_idx, :tta_views],
        )
        print(f"{name} fold={fold} complete")
    prediction = probability.argmax(axis=1)
    quota = quota_predict(probability, np.bincount(labels, minlength=10).tolist())
    result = {
        "model": name,
        "tta_views": tta_views,
        "accuracy": float(accuracy_score(labels, prediction)),
        "macro_f1": float(f1_score(labels, prediction, average="macro")),
        "quota_accuracy": float(accuracy_score(labels, quota)),
        "quota_macro_f1": float(f1_score(labels, quota, average="macro")),
        "per_class_f1": {
            str(label): float(
                f1_score(labels == label, prediction == label, zero_division=0)
            )
            for label in range(10)
        },
    }
    print(
        f"{name} acc={result['accuracy']:.4f} f1={result['macro_f1']:.4f} | "
        f"quota acc={result['quota_accuracy']:.4f} f1={result['quota_macro_f1']:.4f}"
    )
    return result, probability


if __name__ == "__main__":
    train_df = pd.read_csv(ROOT / "student_package" / "train.csv", dtype={"image_id": str})
    labels = train_df["label"].to_numpy(dtype=int)
    mobile = np.load(OUT / "mobilenetv2_features.npz")
    efficient = np.load(OUT / "efficientnetb0_features.npz")
    sources = mobile["source_indices"]
    assert np.array_equal(sources, efficient["source_indices"])
    features = np.concatenate(
        [mobile["train_features"], efficient["train_features"]], axis=1
    )
    valid_views = np.concatenate(
        [mobile["valid_features"], efficient["valid_features"][:, :2]], axis=0
    )
    # valid_features stores only two views. Recover all six generated views from
    # the complete feature matrices to evaluate stronger TTA.
    valid_views = np.concatenate(
        [
            mobile["train_features"].reshape(len(labels), 6, -1),
            efficient["train_features"].reshape(len(labels), 6, -1),
        ],
        axis=2,
    )

    candidate_specs = [
        ("logistic_C0.03", LogisticRegression(C=0.03, class_weight="balanced", max_iter=3000, random_state=SEED), 2),
        ("logistic_C0.03_tta4", LogisticRegression(C=0.03, class_weight="balanced", max_iter=3000, random_state=SEED), 4),
        ("logistic_C0.03_tta6", LogisticRegression(C=0.03, class_weight="balanced", max_iter=3000, random_state=SEED), 6),
        ("linear_svc_C0.003", LinearSVC(C=0.003, class_weight="balanced", dual="auto", random_state=SEED), 6),
        ("linear_svc_C0.01", LinearSVC(C=0.01, class_weight="balanced", dual="auto", random_state=SEED), 6),
        ("ridge_alpha100", RidgeClassifier(alpha=100.0, class_weight="balanced"), 6),
        (
            "lda_shrinkage_auto",
            LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
            6,
        ),
    ]
    results = []
    probability_bank = {}
    for name, estimator, tta_views in candidate_specs:
        result, probability = evaluate(
            name,
            estimator,
            features,
            sources,
            valid_views,
            labels,
            tta_views,
        )
        results.append(result)
        probability_bank[name] = probability
        (LOGS / f"tta_{name}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    summary = pd.DataFrame(results).sort_values("macro_f1", ascending=False)
    summary.drop(columns=["per_class_f1"]).to_csv(
        OUT / "tta_head_summary.csv", index=False
    )
    np.savez_compressed(
        OUT / "tta_head_probabilities.npz",
        labels=labels,
        **probability_bank,
    )
    print("SUMMARY")
    print(
        summary.drop(columns=["per_class_f1"])
        .sort_values("macro_f1", ascending=False)
        .to_string(index=False)
    )

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from experiment_ensemble_features import quota_predict


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "student_package"
OUT = ROOT / "outputs"
LOGS = OUT / "logs"


if __name__ == "__main__":
    train_df = pd.read_csv(PACKAGE / "train.csv", dtype={"image_id": str})
    template = pd.read_csv(PACKAGE / "sample_submission.csv", dtype={"image_id": str})
    labels = train_df["label"].to_numpy(dtype=int)
    quotas = np.bincount(labels, minlength=10).tolist()

    cifar_finetune = np.load(OUT / "cifar56_finetune_probabilities.npz")
    cifar56_seed2 = np.load(OUT / "cifar56_seed2_finetune_probabilities.npz")
    cifar56_seed3 = np.load(OUT / "cifar56_seed3_finetune_probabilities.npz")
    cifar20_finetune = np.load(OUT / "cifar20_finetune_probabilities.npz")
    cifar_pretrained = np.load(OUT / "cifar_pretrained_probabilities.npz")
    old_final = np.load(OUT / "final_test_probabilities.npz")
    old_logistic = np.load(OUT / "tta_head_probabilities.npz")[
        "logistic_C0.03_tta4"
    ]
    old_mlp = np.load(OUT / "feature_mlp_probabilities.npz")["probability"]
    old_finetune = np.load(OUT / "v3_finetune_probabilities.npz")["probabilities"]
    old_oof = 0.5 * old_logistic + 0.4 * old_mlp + 0.1 * old_finetune
    cifar56_ensemble_oof = (
        cifar_finetune["oof_probability"]
        + cifar56_seed2["oof_probability"]
        + cifar56_seed3["oof_probability"]
    ) / 3.0
    cifar56_ensemble_test = (
        cifar_finetune["test_probability"]
        + cifar56_seed2["test_probability"]
        + cifar56_seed3["test_probability"]
    ) / 3.0

    weights = {
        "cifar56_seed_ensemble": 0.5,
        "cifar20_finetune": 0.1,
        "previous_imagenet_ensemble": 0.3,
        "cifar20_pretrained": 0.1,
    }
    train_probability = (
        weights["cifar56_seed_ensemble"] * cifar56_ensemble_oof
        + weights["cifar20_finetune"] * cifar20_finetune["oof_probability"]
        + weights["previous_imagenet_ensemble"] * old_oof
        + weights["cifar20_pretrained"] * cifar_pretrained["cifar_resnet20_train"]
    )
    test_probability = (
        weights["cifar56_seed_ensemble"] * cifar56_ensemble_test
        + weights["cifar20_finetune"] * cifar20_finetune["test_probability"]
        + weights["previous_imagenet_ensemble"] * old_final["blend"]
        + weights["cifar20_pretrained"] * cifar_pretrained["cifar_resnet20_test"]
    )
    train_raw = train_probability.argmax(axis=1)
    train_quota = quota_predict(train_probability, quotas)
    test_prediction = quota_predict(test_probability, quotas)
    assert np.bincount(test_prediction, minlength=10).tolist() == quotas

    submission = template.copy()
    submission["label"] = test_prediction.astype(int)
    assert len(submission) == 378
    assert submission["image_id"].is_unique
    assert submission["image_id"].equals(template["image_id"])
    assert submission["label"].between(0, 9).all()
    submission.to_csv(OUT / "submission_v10_seed_ensemble.csv", index=False)
    submission.to_csv(OUT / "submission.csv", index=False)

    diagnostics = submission.copy()
    diagnostics["confidence"] = test_probability.max(axis=1)
    diagnostics["cifar56_seed_ensemble_probability"] = cifar56_ensemble_test.max(axis=1)
    diagnostics["cifar20_finetune_probability"] = cifar20_finetune[
        "test_probability"
    ].max(axis=1)
    diagnostics["cifar20_pretrained_probability"] = cifar_pretrained[
        "cifar_resnet20_test"
    ].max(axis=1)
    diagnostics["previous_imagenet_probability"] = old_final["blend"].max(axis=1)
    for label in range(10):
        diagnostics[f"p_{label}"] = test_probability[:, label]
    diagnostics.to_csv(OUT / "submission_diagnostics.csv", index=False)

    metrics = {
        "model": "v10_cifar_seed_ensemble_pretrained_imagenet",
        "weights": weights,
        "train_oof_accuracy_raw": float(accuracy_score(labels, train_raw)),
        "train_oof_macro_f1_raw": float(
            f1_score(labels, train_raw, average="macro")
        ),
        "train_oof_accuracy_quota": float(accuracy_score(labels, train_quota)),
        "train_oof_macro_f1_quota": float(
            f1_score(labels, train_quota, average="macro")
        ),
        "class_quotas": quotas,
        "test_prediction_counts": np.bincount(
            test_prediction, minlength=10
        ).tolist(),
        "classification_report_quota": classification_report(
            labels,
            train_quota,
            labels=list(range(10)),
            output_dict=True,
            zero_division=0,
        ),
        "legacy_submission_agreement": float(
            (test_prediction == old_final["prediction"]).mean()
        ),
    }
    (LOGS / "final_v10_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        OUT / "final_v10_probabilities.npz",
        labels=labels,
        train_oof=train_probability,
        train_prediction=train_quota,
        test_probability=test_probability,
        test_prediction=test_prediction,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

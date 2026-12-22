"""Run the optional iterative comparison study for Titanic prediction."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from src.data_processing import FEATURE_COLUMNS, TitanicPreprocessor
from src.iterative_experiment import (
    FEATURE_VARIANTS,
    AnnParameters,
    binary_metrics,
    build_feature_variants,
    train_ann,
)


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs" / "iterative_comparison"
FIGURES = OUTPUT / "figures"
TRAIN_PATH = ROOT / "data" / "titanic_student_train_polluted.csv"
TEST_PATH = ROOT / "data" / "titanic_student_test_polluted.csv"
TRUTH_PATH = ROOT / "data" / "titanic_teacher_test_ground_truth.csv"

SEED = 42
N_SPLITS = 5
EPOCHS = 1000
K_VALUES = (3, 5, 7, 11)
TIMING_REPEATS = 30


def write_json(path: Path, payload: Any) -> None:
    def clean(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(key): clean(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(item) for item in value]
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    path.write_text(
        json.dumps(clean(payload), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configure_logger(path: Path) -> logging.Logger:
    logger = logging.getLogger("titanic_iterative_comparison")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def package_versions() -> dict[str, str]:
    import lxml
    import matplotlib as mpl
    import sklearn

    return {
        "python": sys.version.replace("\n", " "),
        "python_executable": sys.executable,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "matplotlib": mpl.__version__,
        "lxml": lxml.__version__,
    }


def select_best(frame: pd.DataFrame) -> pd.Series:
    """Apply the predeclared CV selection order without using teacher labels."""
    sort_columns = [
        "cv_accuracy_mean",
        "cv_accuracy_std",
        "cv_log_loss_mean",
        "feature_count",
    ]
    ascending = [False, True, True, True]
    if "weights" in frame.columns:
        frame = frame.assign(
            weights_order=np.where(frame["weights"] == "uniform", 0, 1)
        )
        sort_columns.append("weights_order")
        ascending.append(True)
    if "optimizer" in frame.columns:
        frame = frame.assign(
            optimizer_order=np.where(frame["optimizer"] == "gd", 0, 1)
        )
        sort_columns.extend(["optimizer_order", "parameter_count"])
        ascending.extend([True, True])
    elif "parameter_count" in frame.columns:
        sort_columns.append("parameter_count")
        ascending.append(True)
    return frame.sort_values(
        sort_columns, ascending=ascending, kind="stable"
    ).iloc[0]


def config_slug(config: dict[str, Any]) -> str:
    lr = f"{float(config['learning_rate']):g}"
    return (
        f"{config['feature_variant']}__{config['activation']}"
        f"{int(config['hidden_dim'])}__lr{lr}__{config['optimizer']}"
    )


def wilson_interval(correct: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total == 0:
        return (0.0, 1.0)
    p = correct / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    spread = (
        z
        * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)
        / denominator
    )
    return max(0.0, center - spread), min(1.0, center + spread)


def exact_mcnemar(
    baseline_predictions: np.ndarray,
    candidate_predictions: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, Any]:
    baseline_correct = baseline_predictions == y_true
    candidate_correct = candidate_predictions == y_true
    worsened = int(np.sum(baseline_correct & ~candidate_correct))
    improved = int(np.sum(~baseline_correct & candidate_correct))
    discordant = worsened + improved
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(
            math.comb(discordant, index)
            for index in range(min(worsened, improved) + 1)
        ) / (2**discordant)
        p_value = min(1.0, 2.0 * tail)
    return {
        "worsened": worsened,
        "improved": improved,
        "net_total_change": improved - worsened,
        "discordant": discordant,
        "exact_mcnemar_p": p_value,
    }


def prepare_folds(
    train_raw: pd.DataFrame,
    y_train: np.ndarray,
) -> list[dict[str, Any]]:
    splitter = StratifiedKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=SEED
    )
    folds: list[dict[str, Any]] = []
    for fold, (train_index, valid_index) in enumerate(
        splitter.split(train_raw, y_train), start=1
    ):
        fold_train_raw = train_raw.iloc[train_index].reset_index(drop=True)
        fold_valid_raw = train_raw.iloc[valid_index].reset_index(drop=True)
        preprocessor = TitanicPreprocessor().fit(fold_train_raw)
        fold_valid_formal = preprocessor.transform(fold_valid_raw).X
        train_variants = build_feature_variants(
            preprocessor, preprocessor.X_train, fold_train_raw
        )
        valid_variants = build_feature_variants(
            preprocessor, fold_valid_formal, fold_valid_raw
        )
        folds.append(
            {
                "fold": fold,
                "train_index": train_index,
                "valid_index": valid_index,
                "train_raw": fold_train_raw,
                "valid_raw": fold_valid_raw,
                "y_train": y_train[train_index],
                "y_valid": y_train[valid_index],
                "train_features": train_variants,
                "valid_features": valid_variants,
                "preprocessor": preprocessor,
            }
        )
    return folds


def evaluate_knn_cv(
    folds: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fold_rows: list[dict[str, Any]] = []
    for feature_variant in FEATURE_VARIANTS:
        for weights in ("uniform", "distance"):
            for k in K_VALUES:
                for fold_data in folds:
                    X_train = fold_data["train_features"][feature_variant][0]
                    X_valid = fold_data["valid_features"][feature_variant][0]
                    y_train_fold = fold_data["y_train"]
                    y_valid_fold = fold_data["y_valid"]
                    model = KNeighborsClassifier(
                        n_neighbors=k,
                        weights=weights,
                        metric="minkowski",
                        p=2,
                        algorithm="brute",
                    )
                    model.fit(X_train, y_train_fold)
                    probability = model.predict_proba(X_valid)[:, 1]
                    prediction = (probability >= 0.5).astype(int)
                    fold_rows.append(
                        {
                            "model": "KNN",
                            "feature_variant": feature_variant,
                            "feature_count": X_train.shape[1],
                            "weights": weights,
                            "k": k,
                            "fold": fold_data["fold"],
                            "accuracy": float(
                                np.mean(prediction == y_valid_fold)
                            ),
                            "log_loss": float(
                                log_loss(
                                    y_valid_fold,
                                    np.clip(probability, 1e-12, 1 - 1e-12),
                                    labels=[0, 1],
                                )
                            ),
                        }
                    )
    fold_frame = pd.DataFrame(fold_rows)
    summary = (
        fold_frame.groupby(
            ["feature_variant", "feature_count", "weights", "k"], as_index=False
        )
        .agg(
            cv_accuracy_mean=("accuracy", "mean"),
            cv_accuracy_std=("accuracy", lambda values: values.std(ddof=1)),
            cv_accuracy_min=("accuracy", "min"),
            cv_accuracy_max=("accuracy", "max"),
            cv_log_loss_mean=("log_loss", "mean"),
            cv_log_loss_std=("log_loss", lambda values: values.std(ddof=1)),
        )
        .sort_values(
            ["cv_accuracy_mean", "cv_accuracy_std", "cv_log_loss_mean"],
            ascending=[False, True, True],
        )
        .reset_index(drop=True)
    )
    return fold_frame, summary


def build_knn_stages(knn_summary: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    title_by_variant = {
        "formal": "V0：正式 22 维统一特征，uniform 投票",
        "no_cabin": "V1：删除高缺失 CabinDeck 的 9 维",
        "flags": "V2：在正式特征中加入缺失/污染指示变量",
        "flags_no_cabin": "V3：同时采用删除 CabinDeck 与清洗指示变量",
    }
    for version, variant in enumerate(
        ["formal", "no_cabin", "flags", "flags_no_cabin"]
    ):
        candidates = knn_summary[
            (knn_summary["feature_variant"] == variant)
            & (knn_summary["weights"] == "uniform")
        ]
        row = select_best(candidates)
        selected.append(
            {
                "version": f"K{version}",
                "title": title_by_variant[variant],
                "feature_variant": variant,
                "weights": "uniform",
                "k": int(row["k"]),
                "selection_reason": "该版本内部按 5 折 CV 平均准确率选择 k",
            }
        )

    weighted_row = select_best(knn_summary)
    representation = str(weighted_row["feature_variant"])
    selected.append(
        {
            "version": "K4",
            "title": "V4：比较 uniform 与 distance 加权并选择 CV 最优组合",
            "feature_variant": representation,
            "weights": str(weighted_row["weights"]),
            "k": int(weighted_row["k"]),
            "selection_reason": "在全部特征、k 与 uniform/distance 组合中按 CV 选择",
        }
    )

    lookup = knn_summary.set_index(["feature_variant", "weights", "k"])
    enriched = []
    for stage in selected:
        row = lookup.loc[
            (stage["feature_variant"], stage["weights"], stage["k"])
        ]
        enriched.append({**stage, **row.to_dict()})
    stage_frame = pd.DataFrame(enriched)
    decisions = {
        "best_representation_after_weighting": representation,
        "weighting_comparison": knn_summary.to_dict(orient="records"),
        "selection_rule": (
            "CV mean accuracy descending; CV std ascending; CV log-loss ascending; "
            "fewer features; uniform before distance on exact ties."
        ),
    }
    return stage_frame, decisions


def knn_cv_for_config(
    folds: list[dict[str, Any]],
    feature_variant: str,
    k: int,
    weights: str,
) -> dict[str, float]:
    accuracies: list[float] = []
    losses: list[float] = []
    for fold_data in folds:
        X_train = fold_data["train_features"][feature_variant][0]
        X_valid = fold_data["valid_features"][feature_variant][0]
        y_train_fold = fold_data["y_train"]
        y_valid_fold = fold_data["y_valid"]
        model = KNeighborsClassifier(
            n_neighbors=k,
            weights=weights,
            metric="minkowski",
            p=2,
            algorithm="brute",
        ).fit(X_train, y_train_fold)
        probability = model.predict_proba(X_valid)[:, 1]
        prediction = (probability >= 0.5).astype(int)
        accuracies.append(float(np.mean(prediction == y_valid_fold)))
        losses.append(
            float(
                log_loss(
                    y_valid_fold,
                    np.clip(probability, 1e-12, 1 - 1e-12),
                    labels=[0, 1],
                )
            )
        )
    return {
        "cv_accuracy_mean": float(np.mean(accuracies)),
        "cv_accuracy_std": float(np.std(accuracies, ddof=1)),
        "cv_accuracy_min": float(np.min(accuracies)),
        "cv_accuracy_max": float(np.max(accuracies)),
        "cv_log_loss_mean": float(np.mean(losses)),
    }


def train_full_knn(
    variants: dict[str, tuple[np.ndarray, list[str]]],
    y_train: np.ndarray,
    X_test: np.ndarray,
    stage: dict[str, Any],
) -> dict[str, Any]:
    matrix = variants[stage["feature_variant"]][0]
    model = KNeighborsClassifier(
        n_neighbors=stage["k"],
        weights=stage["weights"],
        metric="minkowski",
        p=2,
        algorithm="brute",
    ).fit(matrix, y_train)
    model.predict(X_test)
    durations: list[float] = []
    prediction: np.ndarray | None = None
    for _ in range(TIMING_REPEATS):
        start = time.perf_counter()
        prediction = model.predict(X_test)
        durations.append(time.perf_counter() - start)
    assert prediction is not None
    return {
        "prediction": prediction.astype(int),
        "prediction_seconds_median": float(np.median(durations)),
        "prediction_seconds_std": float(np.std(durations, ddof=1)),
    }


def evaluate_ann_cv_config(
    folds: list[dict[str, Any]],
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    fold_rows = []
    for fold_data in folds:
        X_train = fold_data["train_features"][config["feature_variant"]][0]
        X_valid = fold_data["valid_features"][config["feature_variant"]][0]
        y_train_fold = fold_data["y_train"]
        y_valid_fold = fold_data["y_valid"]
        run = train_ann(
            X_train,
            y_train_fold,
            X_valid,
            hidden_dim=config["hidden_dim"],
            activation=config["activation"],
            learning_rate=config["learning_rate"],
            optimizer=config["optimizer"],
            epochs=EPOCHS,
            seed=SEED + fold_data["fold"],
        )
        probability = run["test_probability"]
        prediction = (probability >= 0.5).astype(int)
        fold_rows.append(
            {
                "model": "ANN",
                "config_id": config_slug(config),
                "feature_variant": config["feature_variant"],
                "feature_count": X_train.shape[1],
                "hidden_dim": config["hidden_dim"],
                "activation": config["activation"],
                "learning_rate": config["learning_rate"],
                "optimizer": config["optimizer"],
                "fold": fold_data["fold"],
                "accuracy": float(np.mean(prediction == y_valid_fold)),
                "log_loss": float(
                    log_loss(
                        y_valid_fold,
                        np.clip(probability, 1e-12, 1 - 1e-12),
                        labels=[0, 1],
                    )
                ),
                "epochs_completed": int(run["completed_epochs"]),
                "final_training_loss": float(run["losses"][-1]),
                "finite": bool(run["finite"]),
            }
        )
    frame = pd.DataFrame(fold_rows)
    input_dim = int(frame["feature_count"].iloc[0])
    parameter_count = (
        input_dim * config["hidden_dim"]
        + config["hidden_dim"]
        + config["hidden_dim"]
        + 1
    )
    summary = {
        **config,
        "config_id": config_slug(config),
        "feature_count": input_dim,
        "parameter_count": parameter_count,
        "cv_accuracy_mean": float(frame["accuracy"].mean()),
        "cv_accuracy_std": float(frame["accuracy"].std(ddof=1)),
        "cv_accuracy_min": float(frame["accuracy"].min()),
        "cv_accuracy_max": float(frame["accuracy"].max()),
        "cv_log_loss_mean": float(frame["log_loss"].mean()),
        "cv_log_loss_std": float(frame["log_loss"].std(ddof=1)),
        "all_folds_finite": bool(frame["finite"].all()),
    }
    return summary, fold_rows


def main() -> None:
    started_at = datetime.now().astimezone()
    OUTPUT.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    logger = configure_logger(OUTPUT / "iterative_comparison_run_log.txt")
    logger.info("Iterative comparison started at %s", started_at.isoformat())
    for path in (TRAIN_PATH, TEST_PATH, TRUTH_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    train_raw = pd.read_csv(TRAIN_PATH)
    test_raw = pd.read_csv(TEST_PATH)
    if len(train_raw) != 445 or len(test_raw) != 446:
        raise AssertionError("Unexpected input row counts.")
    if list(train_raw.columns) != ["Survived", *FEATURE_COLUMNS]:
        raise AssertionError("Unexpected train columns.")
    if list(test_raw.columns) != FEATURE_COLUMNS:
        raise AssertionError("Unexpected test columns.")
    y_train = train_raw["Survived"].to_numpy(dtype=int)
    logger.info(
        "Loaded training features=%s and test features=%s; teacher labels deferred.",
        train_raw.shape,
        test_raw.shape,
    )

    folds = prepare_folds(train_raw, y_train)
    logger.info(
        "Prepared stratified %d-fold split on training labels with random seed %d.",
        N_SPLITS,
        SEED,
    )

    full_preprocessor = TitanicPreprocessor().fit(train_raw)
    full_train_formal = full_preprocessor.transform(
        train_raw, target_column="Survived"
    ).X
    full_test_formal = full_preprocessor.transform(test_raw).X
    full_train_variants = build_feature_variants(
        full_preprocessor, full_train_formal, train_raw
    )
    full_test_variants = build_feature_variants(
        full_preprocessor, full_test_formal, test_raw
    )
    assert full_train_formal.shape == (445, 22)
    assert full_test_formal.shape == (446, 22)

    knn_folds, knn_summary = evaluate_knn_cv(folds)
    knn_stages, knn_decisions = build_knn_stages(knn_summary)
    knn_folds.to_csv(
        OUTPUT / "knn_cv_folds.csv", index=False, encoding="utf-8-sig"
    )
    knn_summary.to_csv(
        OUTPUT / "knn_cv_summary.csv", index=False, encoding="utf-8-sig"
    )
    write_json(OUTPUT / "knn_iteration_decisions.json", knn_decisions)
    logger.info("KNN CV finished: %d candidate configurations.", len(knn_summary))

    # Defer teacher labels until every KNN and ANN test prediction has been generated.
    knn_full_predictions: dict[str, dict[str, Any]] = {}
    for _, stage in knn_stages.iterrows():
        stage_dict = stage.to_dict()
        key = config_slug(
            {
                "feature_variant": stage_dict["feature_variant"],
                "activation": "none",
                "hidden_dim": 0,
                "learning_rate": 0.0,
                "optimizer": "none",
            }
        ) + f"__k{int(stage_dict['k'])}__{stage_dict['weights']}"
        if key not in knn_full_predictions:
            knn_full_predictions[key] = train_full_knn(
                full_train_variants,
                y_train,
                full_test_variants[stage_dict["feature_variant"]][0],
                stage_dict,
            )
        stage_dict["prediction_key"] = key
        knn_stages.loc[stage.name, "prediction_key"] = key

    ann_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
    ann_fold_cache: dict[tuple[Any, ...], list[dict[str, Any]]] = {}

    def key(config: dict[str, Any]) -> tuple[Any, ...]:
        return (
            config["feature_variant"],
            int(config["hidden_dim"]),
            config["activation"],
            round(float(config["learning_rate"]), 10),
            config["optimizer"],
        )

    def ensure_ann(config: dict[str, Any]) -> dict[str, Any]:
        config_key = key(config)
        if config_key not in ann_cache:
            summary, fold_rows = evaluate_ann_cv_config(folds, config)
            ann_cache[config_key] = summary
            ann_fold_cache[config_key] = fold_rows
        return ann_cache[config_key]

    def config(
        feature_variant: str,
        hidden_dim: int,
        activation: str,
        learning_rate: float,
        optimizer: str,
    ) -> dict[str, Any]:
        return {
            "feature_variant": feature_variant,
            "hidden_dim": int(hidden_dim),
            "activation": activation,
            "learning_rate": float(learning_rate),
            "optimizer": optimizer,
        }

    ann_stages: list[dict[str, Any]] = []
    selection_evidence: list[dict[str, Any]] = []

    baseline = config("formal", 16, "relu", 0.01, "gd")
    baseline_result = ensure_ann(baseline)
    ann_stages.append(
        {
            "version": "A0",
            "title": "V0：正式 22 维、ReLU-16、lr=0.01、全批量 GD",
            **baseline_result,
            "selection_reason": "沿用原实验的正式模型基线",
        }
    )

    lr_candidates = [
        config("formal", 16, "relu", rate, "gd")
        for rate in (0.1, 0.01, 0.001, 0.0001)
    ]
    lr_results = pd.DataFrame([ensure_ann(item) for item in lr_candidates])
    best_lr = select_best(lr_results)
    ann_stages.append(
        {
            "version": "A1",
            "title": "V1：仅用训练集 5 折 CV 复核学习率",
            **best_lr.to_dict(),
            "selection_reason": "在四个学习率中按 CV 准确率优先选择",
        }
    )
    selection_evidence.append(
        {"stage": "A1", "candidates": lr_results.to_dict(orient="records")}
    )

    selected_lr = float(best_lr["learning_rate"])
    width_candidates = [
        config("formal", width, "relu", selected_lr, "gd")
        for width in (4, 8, 16, 32)
    ]
    width_results = pd.DataFrame([ensure_ann(item) for item in width_candidates])
    best_width = select_best(width_results)
    ann_stages.append(
        {
            "version": "A2",
            "title": "V2：固定学习率后比较隐藏层宽度 4/8/16/32",
            **best_width.to_dict(),
            "selection_reason": "在相同激活、优化器、学习率和特征下选择宽度",
        }
    )
    selection_evidence.append(
        {"stage": "A2", "candidates": width_results.to_dict(orient="records")}
    )

    selected_width = int(best_width["hidden_dim"])
    activation_candidates = [
        config("formal", selected_width, activation, selected_lr, "gd")
        for activation in ("relu", "sigmoid")
    ]
    activation_results = pd.DataFrame(
        [ensure_ann(item) for item in activation_candidates]
    )
    best_activation = select_best(activation_results)
    ann_stages.append(
        {
            "version": "A3",
            "title": "V3：比较 ReLU 与 Sigmoid 隐藏层激活",
            **best_activation.to_dict(),
            "selection_reason": "保持宽度、学习率、优化器与特征不变",
        }
    )
    selection_evidence.append(
        {"stage": "A3", "candidates": activation_results.to_dict(orient="records")}
    )

    selected_activation = str(best_activation["activation"])
    feature_candidates = [
        config(variant, selected_width, selected_activation, selected_lr, "gd")
        for variant in FEATURE_VARIANTS
    ]
    feature_results = pd.DataFrame([ensure_ann(item) for item in feature_candidates])
    best_feature = select_best(feature_results)
    ann_stages.append(
        {
            "version": "A4",
            "title": "V4：比较正式特征、删除 CabinDeck、加入清洗指示变量",
            **best_feature.to_dict(),
            "selection_reason": "保持网络、学习率与优化器不变，只改变特征版本",
        }
    )
    selection_evidence.append(
        {"stage": "A4", "candidates": feature_results.to_dict(orient="records")}
    )

    selected_feature = str(best_feature["feature_variant"])
    optimizer_candidates = [
        config(selected_feature, selected_width, selected_activation, selected_lr, "gd")
    ]
    optimizer_candidates.extend(
        config(
            selected_feature,
            selected_width,
            selected_activation,
            rate,
            "adam",
        )
        for rate in (0.1, 0.01, 0.003, 0.001)
    )
    unique_optimizer_candidates: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()
    for item in optimizer_candidates:
        if key(item) not in seen_keys:
            unique_optimizer_candidates.append(item)
            seen_keys.add(key(item))
    optimizer_results = pd.DataFrame(
        [ensure_ann(item) for item in unique_optimizer_candidates]
    )
    best_optimizer = select_best(optimizer_results)
    ann_stages.append(
        {
            "version": "A5",
            "title": "V5：比较全批量 GD 与 NumPy 手写 Adam",
            **best_optimizer.to_dict(),
            "selection_reason": "比较当前 GD 与四个 Adam 学习率，全部按 CV 选择",
        }
    )
    selection_evidence.append(
        {"stage": "A5", "candidates": optimizer_results.to_dict(orient="records")}
    )

    ann_stage_frame = pd.DataFrame(ann_stages)
    ann_summary = pd.DataFrame(list(ann_cache.values()))
    ann_folds = pd.DataFrame(
        row for rows in ann_fold_cache.values() for row in rows
    )
    ann_summary.to_csv(
        OUTPUT / "ann_cv_summary.csv", index=False, encoding="utf-8-sig"
    )
    ann_folds.to_csv(
        OUTPUT / "ann_cv_folds.csv", index=False, encoding="utf-8-sig"
    )
    write_json(
        OUTPUT / "ann_iteration_decisions.json",
        {
            "selection_rule": (
                "CV mean accuracy descending; CV std ascending; CV log-loss ascending; "
                "GD before Adam on exact ties; then fewer parameters."
            ),
            "stages": selection_evidence,
        },
    )
    logger.info(
        "ANN CV finished: %d unique configurations across staged selections.",
        len(ann_summary),
    )

    full_ann_runs: dict[str, dict[str, Any]] = {}
    for _, stage in ann_stage_frame.iterrows():
        stage_config = config(
            stage["feature_variant"],
            int(stage["hidden_dim"]),
            stage["activation"],
            float(stage["learning_rate"]),
            stage["optimizer"],
        )
        slug = config_slug(stage_config)
        if slug not in full_ann_runs:
            training_started = time.perf_counter()
            run = train_ann(
                full_train_variants[stage_config["feature_variant"]][0],
                y_train,
                full_test_variants[stage_config["feature_variant"]][0],
                hidden_dim=stage_config["hidden_dim"],
                activation=stage_config["activation"],
                learning_rate=stage_config["learning_rate"],
                optimizer=stage_config["optimizer"],
                epochs=EPOCHS,
                seed=SEED,
            )
            run["training_seconds"] = time.perf_counter() - training_started
            run["config"] = stage_config
            full_ann_runs[slug] = run
        ann_stage_frame.loc[stage.name, "config_id"] = slug

    logger.info(
        "All KNN and ANN test predictions now exist; loading teacher labels for evaluation."
    )
    teacher = pd.read_csv(TRUTH_PATH)
    if len(teacher) != 446 or list(teacher.columns) != ["Survived"]:
        raise AssertionError("Unexpected teacher label shape.")
    y_test = teacher["Survived"].to_numpy(dtype=int)
    baseline_accuracy = max(
        float(np.mean(y_test == 0)), float(np.mean(y_test == 1))
    )

    knn_test_rows = []
    for _, stage in knn_stages.iterrows():
        prediction_key = stage["prediction_key"]
        run = knn_full_predictions[prediction_key]
        metrics = binary_metrics(y_test, run["prediction"])
        low, high = wilson_interval(metrics["correct"], metrics["total"])
        knn_test_rows.append(
            {
                "version": stage["version"],
                "title": stage["title"],
                "feature_variant": stage["feature_variant"],
                "feature_count": int(stage["feature_count"]),
                "weights": stage["weights"],
                "k": int(stage["k"]),
                "cv_accuracy_mean": float(stage["cv_accuracy_mean"]),
                "cv_accuracy_std": float(stage["cv_accuracy_std"]),
                "cv_log_loss_mean": float(stage["cv_log_loss_mean"]),
                "test_accuracy": metrics["accuracy"],
                "test_correct": metrics["correct"],
                "test_ci_low": low,
                "test_ci_high": high,
                "test_precision": metrics["precision"],
                "test_recall": metrics["recall"],
                "test_specificity": metrics["specificity"],
                "test_f1": metrics["f1"],
                "prediction_seconds_median": run[
                    "prediction_seconds_median"
                ],
                "selection_reason": stage["selection_reason"],
            }
        )
    knn_versions = pd.DataFrame(knn_test_rows)

    ann_test_rows = []
    ann_test_predictions: dict[str, np.ndarray] = {}
    ann_test_probabilities: dict[str, np.ndarray] = {}
    for _, stage in ann_stage_frame.iterrows():
        slug = stage["config_id"]
        run = full_ann_runs[slug]
        prediction = (run["test_probability"] >= 0.5).astype(int)
        metrics = binary_metrics(y_test, prediction)
        low, high = wilson_interval(metrics["correct"], metrics["total"])
        ann_test_rows.append(
            {
                "version": stage["version"],
                "title": stage["title"],
                "config_id": slug,
                "feature_variant": stage["feature_variant"],
                "feature_count": int(stage["feature_count"]),
                "hidden_dim": int(stage["hidden_dim"]),
                "activation": stage["activation"],
                "learning_rate": float(stage["learning_rate"]),
                "optimizer": stage["optimizer"],
                "parameter_count": int(stage["parameter_count"]),
                "cv_accuracy_mean": float(stage["cv_accuracy_mean"]),
                "cv_accuracy_std": float(stage["cv_accuracy_std"]),
                "cv_log_loss_mean": float(stage["cv_log_loss_mean"]),
                "test_accuracy": metrics["accuracy"],
                "test_correct": metrics["correct"],
                "test_ci_low": low,
                "test_ci_high": high,
                "test_precision": metrics["precision"],
                "test_recall": metrics["recall"],
                "test_specificity": metrics["specificity"],
                "test_f1": metrics["f1"],
                "initial_training_loss": float(run["losses"][0]),
                "final_training_loss": float(run["losses"][-1]),
                "finite": bool(run["finite"]),
                "completed_epochs": int(run["completed_epochs"]),
                "training_seconds": float(run["training_seconds"]),
                "selection_reason": stage["selection_reason"],
            }
        )
        ann_test_predictions[stage["version"]] = prediction
        ann_test_probabilities[stage["version"]] = run["test_probability"]
    ann_versions = pd.DataFrame(ann_test_rows)

    knn_versions.to_csv(
        OUTPUT / "knn_versions.csv", index=False, encoding="utf-8-sig"
    )
    ann_versions.to_csv(
        OUTPUT / "ann_versions.csv", index=False, encoding="utf-8-sig"
    )

    knn_prediction_frame = {"row_order": np.arange(1, len(y_test) + 1)}
    for version in knn_versions["version"]:
        prediction = knn_full_predictions[
            knn_stages.loc[
                knn_stages["version"] == version, "prediction_key"
            ].iloc[0]
        ]["prediction"]
        knn_prediction_frame[f"prediction_{version}"] = prediction
    pd.DataFrame(knn_prediction_frame).to_csv(
        OUTPUT / "knn_version_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    ann_prediction_frame = {"row_order": np.arange(1, len(y_test) + 1)}
    for version in ann_versions["version"]:
        ann_prediction_frame[f"prediction_{version}"] = ann_test_predictions[
            version
        ]
        ann_prediction_frame[f"probability_{version}"] = ann_test_probabilities[
            version
        ]
    pd.DataFrame(ann_prediction_frame).to_csv(
        OUTPUT / "ann_version_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    paired_rows: list[dict[str, Any]] = []
    for model_name, versions, predictions in [
        ("KNN", knn_versions, {
            row["version"]: knn_full_predictions[row["prediction_key"]][
                "prediction"
            ]
            for _, row in knn_stages.iterrows()
        }),
        ("ANN", ann_versions, ann_test_predictions),
    ]:
        ordered = list(versions["version"])
        for baseline_version, candidate_version in zip(ordered, ordered[1:]):
            result = exact_mcnemar(
                predictions[baseline_version],
                predictions[candidate_version],
                y_test,
            )
            paired_rows.append(
                {
                    "model": model_name,
                    "previous_version": baseline_version,
                    "candidate_version": candidate_version,
                    **result,
                }
            )
    pd.DataFrame(paired_rows).to_csv(
        OUTPUT / "paired_version_changes.csv",
        index=False,
        encoding="utf-8-sig",
    )

    loss_rows = []
    for slug, run in full_ann_runs.items():
        for epoch, loss in enumerate(run["losses"]):
            loss_rows.append(
                {"config_id": slug, "epoch": epoch, "loss": loss}
            )
    pd.DataFrame(loss_rows).to_csv(
        OUTPUT / "ann_full_loss_history.csv",
        index=False,
        encoding="utf-8-sig",
    )

    final_ann_slug = str(ann_versions.iloc[-1]["config_id"])
    final_parameters: AnnParameters = full_ann_runs[final_ann_slug]["parameters"]
    np.savez_compressed(
        OUTPUT / "ann_final_weights.npz",
        W1=final_parameters.W1,
        b1=final_parameters.b1,
        W2=final_parameters.W2,
        b2=final_parameters.b2,
    )

    # Figures based only on persisted actual results.
    plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})

    uniform = knn_summary[knn_summary["weights"] == "uniform"].copy()
    fig, ax = plt.subplots(figsize=(9.2, 5.1))
    for variant, subset in uniform.groupby("feature_variant", sort=False):
        subset = subset.sort_values("k")
        ax.errorbar(
            subset["k"],
            subset["cv_accuracy_mean"] * 100,
            yerr=subset["cv_accuracy_std"] * 100,
            marker="o",
            capsize=3,
            linewidth=1.8,
            label=variant,
        )
    ax.set_xlabel("Number of neighbors (k)")
    ax.set_ylabel("5-fold CV mean accuracy (%)")
    ax.set_title("KNN feature-version comparison under uniform voting")
    ax.set_xticks(K_VALUES)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(
        FIGURES / "iterative_fig1_knn_cv_feature_versions.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)

    def save_progress_figure(
        frame: pd.DataFrame,
        path: Path,
        title: str,
        version_labels: list[str],
    ) -> None:
        fig, ax = plt.subplots(figsize=(9.4, 5.0))
        x = np.arange(len(frame))
        width = 0.36
        ax.bar(
            x - width / 2,
            frame["cv_accuracy_mean"] * 100,
            width,
            label="5-fold CV mean",
            color="#4C78A8",
        )
        ax.bar(
            x + width / 2,
            frame["test_accuracy"] * 100,
            width,
            label="Final test",
            color="#F58518",
        )
        ax.set_xticks(x, version_labels)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.22)
        ax.legend(frameon=False)
        minimum = min(
            frame["cv_accuracy_mean"].min(), frame["test_accuracy"].min()
        ) * 100
        maximum = max(
            frame["cv_accuracy_mean"].max(), frame["test_accuracy"].max()
        ) * 100
        ax.set_ylim(max(0, minimum - 8), min(100, maximum + 8))
        fig.tight_layout()
        fig.savefig(path, dpi=220, bbox_inches="tight")
        plt.close(fig)

    save_progress_figure(
        knn_versions,
        FIGURES / "iterative_fig2_knn_version_progress.png",
        "KNN staged feature and weighting improvements",
        [f"{row.version}\nk={int(row.k)}" for _, row in knn_versions.iterrows()],
    )
    save_progress_figure(
        ann_versions,
        FIGURES / "iterative_fig3_ann_version_progress.png",
        "ANN staged architecture, feature, and optimizer improvements",
        [f"{row.version}\n{row.optimizer}" for _, row in ann_versions.iterrows()],
    )

    baseline_slug = str(ann_versions.iloc[0]["config_id"])
    final_slug = str(ann_versions.iloc[-1]["config_id"])
    fig, ax = plt.subplots(figsize=(9.4, 5.1))
    for slug, label, color in [
        (baseline_slug, "A0 formal baseline", "#4C78A8"),
        (final_slug, "A5 selected final", "#E45756"),
    ]:
        losses = full_ann_runs[slug]["losses"]
        ax.plot(
            np.arange(len(losses)),
            losses,
            label=label,
            linewidth=1.7,
            color=color,
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training binary cross-entropy")
    ax.set_title("Full-training loss: formal baseline versus selected final ANN")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(
        FIGURES / "iterative_fig4_ann_baseline_vs_final_loss.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)

    best_knn_version = knn_versions.sort_values(
        ["cv_accuracy_mean", "cv_accuracy_std", "cv_log_loss_mean"],
        ascending=[False, True, True],
    ).iloc[0]
    best_ann_version = ann_versions.sort_values(
        ["cv_accuracy_mean", "cv_accuracy_std", "cv_log_loss_mean"],
        ascending=[False, True, True],
    ).iloc[0]
    summary = {
        "baseline_accuracy": baseline_accuracy,
        "best_knn_by_cv": best_knn_version.to_dict(),
        "best_ann_by_cv": best_ann_version.to_dict(),
        "knn_version_results": knn_versions.to_dict(orient="records"),
        "ann_version_results": ann_versions.to_dict(orient="records"),
        "paired_changes": paired_rows,
        "final_ann_config_id": final_ann_slug,
        "teacher_label_boundary": (
            "Loaded only after all KNN and ANN final test predictions were generated."
        ),
    }
    write_json(OUTPUT / "iterative_comparison_summary.json", summary)

    environment = {
        "run_started_at": started_at.isoformat(),
        "run_finished_at": datetime.now().astimezone().isoformat(),
        "random_seed": SEED,
        "n_splits": N_SPLITS,
        "epochs": EPOCHS,
        "knn_k_values": K_VALUES,
        "feature_variants": FEATURE_VARIANTS,
        "input_sha256": {
            "train": sha256(TRAIN_PATH),
            "test": sha256(TEST_PATH),
            "ground_truth": sha256(TRUTH_PATH),
        },
        "versions": package_versions(),
        "commands": [
            "python run_experiment.py",
            "python run_iterative_comparison.py",
        ],
    }
    write_json(OUTPUT / "iterative_comparison_environment.json", environment)

    logger.info(
        "Best KNN by CV: %s CV=%.6f test=%.6f",
        best_knn_version["version"],
        best_knn_version["cv_accuracy_mean"],
        best_knn_version["test_accuracy"],
    )
    logger.info(
        "Best ANN by CV: %s CV=%.6f test=%.6f config=%s",
        best_ann_version["version"],
        best_ann_version["cv_accuracy_mean"],
        best_ann_version["test_accuracy"],
        best_ann_version["config_id"],
    )
    logger.info("Finished at %s", environment["run_finished_at"])
    print("Iterative comparison completed.")


if __name__ == "__main__":
    main()

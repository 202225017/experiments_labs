"""Run the complete Titanic KNN and hand-written NumPy ANN experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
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
from matplotlib.ticker import FuncFormatter

from src.data_processing import (
    FEATURE_COLUMNS,
    TitanicPreprocessor,
    build_data_audit,
    build_raw_value_counts,
    duplicate_audit,
)
from src.experiments import (
    ANN_EPOCHS,
    HIDDEN_DIM,
    LEARNING_RATES,
    SEED,
    TIMING_REPEATS,
    run_ann_experiments,
    run_knn_experiment,
)


ROOT = Path(__file__).resolve().parent
INPUT_FILES = {
    "train": ROOT / "data" / "titanic_student_train_polluted.csv",
    "test": ROOT / "data" / "titanic_student_test_polluted.csv",
    "ground_truth": ROOT / "data" / "titanic_teacher_test_ground_truth.csv",
}
OUTPUT = ROOT / "outputs"
FIGURES = OUTPUT / "figures"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    def json_safe(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(key): json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [json_safe(item) for item in value]
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    path.write_text(
        json.dumps(
            json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False
        ),
        encoding="utf-8",
    )


def exact_accuracy(y_true: np.ndarray, predictions: np.ndarray) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    predictions = np.asarray(predictions).reshape(-1)
    if y_true.shape != predictions.shape:
        raise AssertionError(
            f"Label/prediction shape mismatch: {y_true.shape} vs {predictions.shape}"
        )
    return float(np.mean(y_true == predictions))


def package_versions() -> dict[str, str]:
    import matplotlib as mpl
    import numpy as np_version
    import pandas as pd_version
    import sklearn

    return {
        "python": sys.version.replace("\n", " "),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "numpy": np_version.__version__,
        "pandas": pd_version.__version__,
        "scikit-learn": sklearn.__version__,
        "matplotlib": mpl.__version__,
    }


def configure_logging(path: Path) -> logging.Logger:
    logger = logging.getLogger("titanic_experiment")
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


def save_knn_figure(knn_results: pd.DataFrame) -> Path:
    path = FIGURES / "figure_1_knn_accuracy_and_time.png"
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    k_labels = [f"k={value}" for value in knn_results["k"]]
    accuracy = knn_results["test_accuracy"] * 100
    milliseconds = knn_results["prediction_seconds_median"] * 1000
    colors = ["#3D6E8F", "#6096B4", "#93BFCF", "#BDCDD6"]

    bars = axes[0].bar(k_labels, accuracy, color=colors, edgecolor="#26394A")
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_title("Accuracy for fixed KNN settings")
    axes[0].grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, accuracy):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.5,
            f"{value:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    bars = axes[1].bar(k_labels, milliseconds, color=colors, edgecolor="#26394A")
    axes[1].set_ylabel("Batch prediction time (ms)")
    axes[1].set_title(f"Median time over {TIMING_REPEATS} runs (446 rows)")
    axes[1].grid(axis="y", alpha=0.25)
    y_padding = max(milliseconds) * 0.18 if max(milliseconds) > 0 else 0.01
    axes[1].set_ylim(0, max(milliseconds) + y_padding)
    for bar, value in zip(bars, milliseconds):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            value + y_padding * 0.16,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def save_ann_loss_figure(loss_history: pd.DataFrame) -> Path:
    path = FIGURES / "figure_2_ann_training_loss.png"
    fig, ax = plt.subplots(figsize=(9.2, 5.3))
    all_finite = np.isfinite(loss_history["loss"]).all()
    if all_finite:
        positive = loss_history.loc[loss_history["loss"] > 0, "loss"]
        lower = max(float(positive.min()), 1e-8)
        upper = float(loss_history["loss"].max())
        if upper > 0:
            ax.set_ylim(lower * 0.8, upper * 1.08)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))

    colors = {
        0.1: "#C44E52",
        0.01: "#1F77B4",
        0.001: "#2CA02C",
        0.0001: "#9467BD",
    }
    for learning_rate in LEARNING_RATES:
        subset = loss_history[loss_history["learning_rate"] == learning_rate]
        if subset.empty:
            continue
        ax.plot(
            subset["epoch"],
            subset["loss"],
            linewidth=1.65,
            label=f"lr={learning_rate:g}",
            color=colors[learning_rate],
        )
    ax.set_xlabel("Epoch (full-batch update)")
    ax.set_ylabel("Training binary cross-entropy (log scale)")
    ax.set_title("Raw training loss for four learning rates")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(frameon=False, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def describe_loss_behaviour(row: pd.Series) -> str:
    if not bool(row["finite"]):
        return "发散或中止"
    initial = float(row["initial_loss"])
    final = float(row["final_training_loss"])
    drop_ratio = (initial - final) / initial if initial > 0 else 0.0
    last_100_relative_drop = float(row["last_100_drop_over_final"])
    upward_steps = int(row["loss_upward_steps"])
    if drop_ratio < 0.10:
        return "下降极慢，明显训练不充分"
    if last_100_relative_drop < 0.01 and upward_steps == 0:
        return "已明显下降，末段趋于平稳"
    if upward_steps == 0:
        return "持续单调下降，末段仍有可见改进"
    if drop_ratio >= 0.10:
        return "总体下降，但存在局部回升"
    return "下降有限"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repeats",
        type=int,
        default=TIMING_REPEATS,
        help="Number of timed KNN batch-prediction runs per k.",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be positive")

    started_at = datetime.now().astimezone()
    OUTPUT.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT / "run_log.txt"
    logger = configure_logging(log_path)
    logger.info("Experiment started at %s", started_at.isoformat())
    logger.info("Random seed: %d; KNN timing repeats: %d", SEED, args.repeats)

    for path in INPUT_FILES.values():
        if not path.exists():
            raise FileNotFoundError(path)

    train_raw = pd.read_csv(INPUT_FILES["train"])
    test_raw = pd.read_csv(INPUT_FILES["test"])
    if list(train_raw.columns) != ["Survived", *FEATURE_COLUMNS]:
        raise AssertionError(f"Unexpected training columns: {list(train_raw.columns)}")
    if list(test_raw.columns) != FEATURE_COLUMNS:
        raise AssertionError(f"Unexpected test columns: {list(test_raw.columns)}")
    if len(train_raw) != 445 or len(test_raw) != 446:
        raise AssertionError("Unexpected train/test row counts.")
    if not train_raw["Survived"].isin([0, 1]).all():
        raise AssertionError("Training labels must be binary.")
    y_train = train_raw["Survived"].to_numpy(dtype=int)
    logger.info(
        "Loaded train=%s, test=%s; labels are intentionally deferred until all predictions.",
        train_raw.shape,
        test_raw.shape,
    )

    audit = build_data_audit(train_raw, test_raw)
    audit.to_csv(OUTPUT / "data_audit.csv", index=False, encoding="utf-8-sig")
    pd.concat(
        [
            build_raw_value_counts(train_raw, "train"),
            build_raw_value_counts(test_raw, "test"),
        ],
        ignore_index=True,
    ).to_csv(OUTPUT / "raw_category_value_counts.csv", index=False, encoding="utf-8-sig")

    duplicates = duplicate_audit(train_raw, test_raw)
    write_json(OUTPUT / "duplicate_audit.json", duplicates)
    logger.info(
        "Duplicate audit: train=%d, test=%d, conflicting train groups=%d; all retained.",
        duplicates["train_duplicate_rows_after_first"],
        duplicates["test_duplicate_rows_after_first"],
        duplicates["conflicting_feature_groups"],
    )

    preprocessor = TitanicPreprocessor().fit(train_raw)
    train_processed = preprocessor.transform(train_raw, target_column="Survived")
    test_processed = preprocessor.transform(test_raw)
    if train_processed.X.shape[1] != test_processed.X.shape[1]:
        raise AssertionError("Train/test feature dimensions differ.")
    if not np.isfinite(train_processed.X).all() or not np.isfinite(
        test_processed.X
    ).all():
        raise AssertionError("Processed matrices must be finite.")
    if len(train_processed.cleaned) != 445 or len(test_processed.cleaned) != 446:
        raise AssertionError("Rows were unexpectedly removed during preprocessing.")

    train_processed.cleaned.to_csv(
        OUTPUT / "train_cleaned.csv", index=False, encoding="utf-8-sig"
    )
    test_processed.cleaned.to_csv(
        OUTPUT / "test_cleaned.csv", index=False, encoding="utf-8-sig"
    )
    np.savez_compressed(
        OUTPUT / "shared_feature_matrices.npz",
        X_train=train_processed.X,
        y_train=y_train,
        X_test=test_processed.X,
        feature_names=np.asarray(preprocessor.feature_names),
    )
    processing_metadata = {
        "preprocessor": preprocessor.metadata(),
        "train_missing_before_fill": train_processed.missing_before_fill,
        "test_missing_before_fill": test_processed.missing_before_fill,
        "train_fill_counts": train_processed.fill_counts,
        "test_fill_counts": test_processed.fill_counts,
        "train_matrix_shape": list(train_processed.X.shape),
        "test_matrix_shape": list(test_processed.X.shape),
        "train_rows_preserved": len(train_processed.cleaned),
        "test_rows_preserved": len(test_processed.cleaned),
    }
    write_json(OUTPUT / "preprocessing_metadata.json", processing_metadata)
    logger.info(
        "Shared feature matrix created: train=%s, test=%s, feature_count=%d.",
        train_processed.X.shape,
        test_processed.X.shape,
        len(preprocessor.feature_names),
    )
    logger.info("Feature names: %s", preprocessor.feature_names)

    knn_summary, knn_predictions, knn_timing = run_knn_experiment(
        train_processed.X,
        y_train,
        test_processed.X,
        repeats=args.repeats,
    )
    pd.DataFrame(knn_timing).to_csv(
        OUTPUT / "knn_timing_runs.csv", index=False, encoding="utf-8"
    )
    logger.info("KNN predictions completed for k=%s.", list(knn_predictions))

    ann_summary, ann_predictions, ann_full = run_ann_experiments(
        train_processed.X, y_train, test_processed.X, seed=SEED
    )
    logger.info(
        "ANN predictions completed for all learning rates. Ground truth not yet read."
    )

    # The teacher labels are loaded only after every KNN and ANN prediction exists.
    ground_truth = pd.read_csv(INPUT_FILES["ground_truth"])
    if len(ground_truth) != 446 or list(ground_truth.columns) != ["Survived"]:
        raise AssertionError("Unexpected teacher-label file shape or columns.")
    if not ground_truth["Survived"].isin([0, 1]).all():
        raise AssertionError("Teacher labels must be binary.")
    y_test = ground_truth["Survived"].to_numpy(dtype=int)
    logger.info(
        "Ground truth loaded after predictions; distribution=%s.",
        ground_truth["Survived"].value_counts().sort_index().to_dict(),
    )

    for row in knn_summary:
        predicted = knn_predictions[int(row["k"])]
        row["test_accuracy"] = exact_accuracy(y_test, predicted)
        row["correct"] = int(np.sum(predicted == y_test))
        row["total"] = len(y_test)
    knn_results = pd.DataFrame(knn_summary)
    knn_results = knn_results.sort_values(
        ["test_accuracy", "prediction_seconds_median"],
        ascending=[False, True],
        kind="stable",
    ).reset_index(drop=True)
    knn_results["rank_accuracy_first"] = np.arange(1, len(knn_results) + 1)
    knn_results.to_csv(OUTPUT / "knn_results.csv", index=False, encoding="utf-8")
    pd.DataFrame(
        {
            "row_order": np.arange(1, len(y_test) + 1),
            **{
                f"prediction_k{k}": knn_predictions[k]
                for k in sorted(knn_predictions)
            },
        }
    ).to_csv(OUTPUT / "knn_predictions.csv", index=False, encoding="utf-8")

    ann_result_rows: list[dict[str, Any]] = []
    loss_rows: list[dict[str, Any]] = []
    gradient_rows: list[dict[str, Any]] = []
    for row in ann_summary:
        learning_rate = float(row["learning_rate"])
        row["test_accuracy"] = exact_accuracy(y_test, ann_predictions[learning_rate])
        row["correct"] = int(np.sum(ann_predictions[learning_rate] == y_test))
        row["total"] = len(y_test)
        row["behaviour"] = describe_loss_behaviour(pd.Series(row))
        ann_result_rows.append(row)
        run = ann_full[learning_rate]
        for epoch, (loss, grad_norm) in enumerate(
            zip(run["losses"], np.append(run["gradient_norms"], np.nan))
        ):
            loss_rows.append(
                {
                    "learning_rate": learning_rate,
                    "epoch": epoch,
                    "loss": loss,
                }
            )
            if epoch < len(run["gradient_norms"]):
                gradient_rows.append(
                    {
                        "learning_rate": learning_rate,
                        "epoch": epoch + 1,
                        "gradient_norm": grad_norm,
                    }
                )
        np.savez_compressed(
            OUTPUT / f"ann_weights_lr_{learning_rate:g}.npz",
            W1=run["parameters"].W1,
            b1=run["parameters"].b1,
            W2=run["parameters"].W2,
            b2=run["parameters"].b2,
        )
    ann_results = pd.DataFrame(ann_result_rows).sort_values(
        ["test_accuracy", "final_training_loss"],
        ascending=[False, True],
        kind="stable",
    ).reset_index(drop=True)
    ann_results["rank_accuracy_then_loss"] = np.arange(1, len(ann_results) + 1)
    ann_results.to_csv(OUTPUT / "ann_results.csv", index=False, encoding="utf-8")
    loss_history = pd.DataFrame(loss_rows)
    loss_history.to_csv(
        OUTPUT / "ann_loss_history.csv", index=False, encoding="utf-8"
    )
    pd.DataFrame(gradient_rows).to_csv(
        OUTPUT / "ann_gradient_norms.csv", index=False, encoding="utf-8"
    )
    ann_prediction_frame = {"row_order": np.arange(1, len(y_test) + 1)}
    for learning_rate in LEARNING_RATES:
        ann_prediction_frame[f"prediction_lr_{learning_rate:g}"] = ann_predictions[
            learning_rate
        ]
        ann_prediction_frame[f"probability_lr_{learning_rate:g}"] = ann_full[
            learning_rate
        ]["test_probabilities"]
    pd.DataFrame(ann_prediction_frame).to_csv(
        OUTPUT / "ann_predictions.csv", index=False, encoding="utf-8"
    )

    save_knn_figure(knn_results)
    save_ann_loss_figure(loss_history)

    best_knn = knn_results.iloc[0].to_dict()
    best_ann = ann_results.iloc[0].to_dict()
    baseline_accuracy = max(float(np.mean(y_test == 0)), float(np.mean(y_test == 1)))
    comparison = {
        "test_majority_baseline_accuracy": baseline_accuracy,
        "best_knn": best_knn,
        "best_ann": best_ann,
        "best_knn_minus_ann_accuracy": float(
            best_knn["test_accuracy"] - best_ann["test_accuracy"]
        ),
        "best_accuracy": float(
            max(best_knn["test_accuracy"], best_ann["test_accuracy"])
        ),
        "best_model": (
            "KNN"
            if best_knn["test_accuracy"] > best_ann["test_accuracy"]
            else "ANN"
            if best_ann["test_accuracy"] > best_knn["test_accuracy"]
            else "Tie"
        ),
        "teacher_label_usage": (
            "Loaded only after every KNN and ANN test prediction was produced; "
            "used only for final evaluation and the prescribed test-based model selection."
        ),
    }
    write_json(OUTPUT / "summary.json", comparison)

    file_hashes = {key: sha256(path) for key, path in INPUT_FILES.items()}
    environment = {
        "run_started_at": started_at.isoformat(),
        "run_finished_at": datetime.now().astimezone().isoformat(),
        "random_seed": SEED,
        "command": " ".join(sys.argv),
        "working_directory": str(ROOT),
        "input_sha256": file_hashes,
        "versions": package_versions(),
        "row_counts": {"train": len(train_raw), "test": len(test_raw)},
        "ann": {
            "hidden_dim": HIDDEN_DIM,
            "epochs": ANN_EPOCHS,
            "learning_rates": LEARNING_RATES,
            "weight_init": "shared He-normal W1; shared Xavier-uniform W2; biases zero",
        },
        "knn": {
            "k_values": sorted(knn_predictions),
            "parameters": {
                "weights": "uniform",
                "metric": "Minkowski p=2 (Euclidean)",
                "algorithm": "brute",
            },
            "timing_repeats": args.repeats,
        },
    }
    write_json(OUTPUT / "environment.json", environment)
    environment_text = [
        "Titanic KNN / NumPy ANN experiment environment",
        f"Run started: {environment['run_started_at']}",
        f"Run finished: {environment['run_finished_at']}",
        f"Command: {environment['command']}",
        f"Random seed: {SEED}",
        f"Train rows: {len(train_raw)}; test rows: {len(test_raw)}",
        f"Processed feature count: {len(preprocessor.feature_names)}",
        "",
        "Core versions:",
        *[
            f"{name}: {version}"
            for name, version in environment["versions"].items()
        ],
        "",
        "Input SHA-256:",
        *[f"{name}: {digest}" for name, digest in file_hashes.items()],
        "",
        "Ground-truth label boundary:",
        comparison["teacher_label_usage"],
    ]
    (OUTPUT / "environment.txt").write_text(
        "\n".join(environment_text) + "\n", encoding="utf-8"
    )

    logger.info("KNN results:\n%s", knn_results.to_string(index=False))
    logger.info("ANN results:\n%s", ann_results.to_string(index=False))
    logger.info(
        "Experiment complete: best KNN k=%s accuracy=%.6f; best ANN lr=%s accuracy=%.6f.",
        int(best_knn["k"]),
        best_knn["test_accuracy"],
        float(best_ann["learning_rate"]),
        best_ann["test_accuracy"],
    )
    logger.info("Finished at %s", environment["run_finished_at"])
    print("Experiment 2 baseline completed.")


if __name__ == "__main__":
    main()

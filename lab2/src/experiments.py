"""KNN and NumPy ANN experiment runners."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from src.numpy_neural_network import initialize_parameters, train


K_VALUES = [3, 5, 7, 11]
LEARNING_RATES = [0.1, 0.01, 0.001, 0.0001]
ANN_EPOCHS = 1000
HIDDEN_DIM = 16
SEED = 42
TIMING_REPEATS = 30


def run_knn_experiment(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    repeats: int = TIMING_REPEATS,
) -> tuple[list[dict[str, Any]], dict[int, np.ndarray], list[dict[str, Any]]]:
    results: list[dict[str, Any]] = []
    predictions: dict[int, np.ndarray] = {}
    timing_rows: list[dict[str, Any]] = []

    for k in K_VALUES:
        model = KNeighborsClassifier(
            n_neighbors=k,
            weights="uniform",
            metric="minkowski",
            p=2,
            algorithm="brute",
        )
        model.fit(X_train, y_train)
        model.predict(X_test)  # One warm-up prediction per k.
        durations: list[float] = []
        latest_prediction: np.ndarray | None = None
        for repeat_index in range(repeats):
            start = time.perf_counter()
            latest_prediction = model.predict(X_test)
            elapsed = time.perf_counter() - start
            durations.append(elapsed)
            timing_rows.append(
                {
                    "k": k,
                    "repeat": repeat_index + 1,
                    "seconds_for_446_rows": elapsed,
                }
            )
        assert latest_prediction is not None
        predictions[k] = latest_prediction.astype(int)
        results.append(
            {
                "k": k,
                "prediction_seconds_median": float(np.median(durations)),
                "prediction_seconds_mean": float(np.mean(durations)),
                "prediction_seconds_std": float(np.std(durations, ddof=1)),
                "prediction_seconds_min": float(np.min(durations)),
                "prediction_seconds_max": float(np.max(durations)),
                "timing_repeats": repeats,
            }
        )
    return results, predictions, timing_rows


def run_ann_experiments(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], dict[float, np.ndarray], dict[float, dict[str, Any]]]:
    initial = initialize_parameters(X_train.shape[1], HIDDEN_DIM, seed)
    summaries: list[dict[str, Any]] = []
    predictions: dict[float, np.ndarray] = {}
    full_results: dict[float, dict[str, Any]] = {}

    for learning_rate in LEARNING_RATES:
        started = time.perf_counter()
        run = train(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            initial=initial,
            learning_rate=learning_rate,
            epochs=ANN_EPOCHS,
        )
        training_seconds = time.perf_counter() - started
        test_probabilities = run["test_probabilities"]
        test_predictions = (test_probabilities >= 0.5).astype(int)
        predictions[learning_rate] = test_predictions
        losses = run["losses"]
        loss_differences = np.diff(losses)
        summaries.append(
            {
                "learning_rate": learning_rate,
                "epochs_requested": ANN_EPOCHS,
                "epochs_completed": int(run["completed_epochs"]),
                "initial_loss": float(losses[0]),
                "final_training_loss": float(losses[-1]),
                "minimum_training_loss": float(np.nanmin(losses)),
                "loss_decrease": float(losses[0] - losses[-1]),
                "last_100_loss_drop": float(losses[-101] - losses[-1]),
                "last_100_drop_over_final": float(
                    (losses[-101] - losses[-1]) / losses[-1]
                ),
                "loss_upward_steps": int(np.sum(loss_differences > 0.0)),
                "maximum_single_epoch_increase": float(
                    max(0.0, loss_differences.max())
                ),
                "finite": bool(run["finite"]),
                "training_seconds": float(training_seconds),
                "final_gradient_norm": float(run["gradient_norms"][-1])
                if len(run["gradient_norms"])
                else float("nan"),
            }
        )
        full_results[learning_rate] = run
    return summaries, predictions, full_results

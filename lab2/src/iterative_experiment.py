"""Reusable components for the optional iterative model comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.data_processing import (
    AGE_MAX,
    AGE_MIN,
    FAMILY_MAX,
    FAMILY_MIN,
    FARE_MAX,
    FARE_MIN,
    TitanicPreprocessor,
    extract_cabin_deck,
)


FEATURE_VARIANTS = (
    "formal",
    "no_cabin",
    "flags",
    "flags_no_cabin",
)


@dataclass(frozen=True)
class AnnParameters:
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray

    def copy(self) -> "AnnParameters":
        return AnnParameters(
            W1=self.W1.copy(),
            b1=self.b1.copy(),
            W2=self.W2.copy(),
            b2=self.b2.copy(),
        )


def quality_flags(raw: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Indicators for imputed numeric values and whether a cabin was recorded."""
    age = pd.to_numeric(raw["Age"], errors="coerce")
    sibsp = pd.to_numeric(raw["SibSp"], errors="coerce")
    parch = pd.to_numeric(raw["Parch"], errors="coerce")
    fare = pd.to_numeric(raw["Fare"], errors="coerce")
    age_flag = age.isna() | ~age.between(AGE_MIN, AGE_MAX)
    family_flag = (
        sibsp.isna()
        | ~sibsp.between(FAMILY_MIN, FAMILY_MAX)
        | parch.isna()
        | ~parch.between(FAMILY_MIN, FAMILY_MAX)
    )
    fare_flag = fare.isna() | ~fare.between(FARE_MIN, FARE_MAX)
    cabin_known = extract_cabin_deck(raw["Cabin"]).ne("Unknown").astype(int)
    flags = np.column_stack(
        [
            age_flag.to_numpy(dtype=float),
            family_flag.to_numpy(dtype=float),
            fare_flag.to_numpy(dtype=float),
            cabin_known.to_numpy(dtype=float),
        ]
    )
    return flags, [
        "AgeWasMissingOrInvalid",
        "FamilyWasInvalid",
        "FareWasMissingOrInvalid",
        "CabinKnown",
    ]


def build_feature_variants(
    preprocessor: TitanicPreprocessor,
    formal_matrix: np.ndarray,
    raw: pd.DataFrame,
) -> dict[str, tuple[np.ndarray, list[str]]]:
    formal_names = list(preprocessor.feature_names)
    no_cabin_indices = [
        index
        for index, name in enumerate(formal_names)
        if not name.startswith("CabinDeck_")
    ]
    no_cabin_names = [formal_names[index] for index in no_cabin_indices]
    flags, flag_names = quality_flags(raw)

    variants = {
        "formal": (formal_matrix.copy(), formal_names),
        "no_cabin": (
            formal_matrix[:, no_cabin_indices].copy(),
            no_cabin_names,
        ),
        "flags": (
            np.hstack([formal_matrix, flags]),
            formal_names + flag_names,
        ),
        "flags_no_cabin": (
            np.hstack([formal_matrix[:, no_cabin_indices], flags]),
            no_cabin_names + flag_names,
        ),
    }
    for name, (matrix, names) in variants.items():
        if matrix.shape[1] != len(names):
            raise AssertionError(f"Feature-name mismatch for {name}.")
        if not np.isfinite(matrix).all():
            raise AssertionError(f"Non-finite features in variant {name}.")
    return variants


def initialize_ann(
    input_dim: int, hidden_dim: int, activation: str, seed: int
) -> AnnParameters:
    rng = np.random.default_rng(seed)
    if activation == "relu":
        hidden_scale = np.sqrt(2.0 / input_dim)
    elif activation == "sigmoid":
        hidden_scale = np.sqrt(1.0 / input_dim)
    else:
        raise ValueError(f"Unknown activation: {activation}")
    W1 = rng.normal(0.0, hidden_scale, size=(input_dim, hidden_dim))
    b1 = np.zeros((1, hidden_dim), dtype=np.float64)
    W2 = rng.uniform(
        -np.sqrt(6.0 / (hidden_dim + 1)),
        np.sqrt(6.0 / (hidden_dim + 1)),
        size=(hidden_dim, 1),
    )
    b2 = np.zeros((1, 1), dtype=np.float64)
    return AnnParameters(W1=W1, b1=b1, W2=W2, b2=b2)


def activate(z: np.ndarray, activation: str) -> np.ndarray:
    if activation == "relu":
        return np.maximum(0.0, z)
    if activation == "sigmoid":
        clipped = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-clipped))
    raise ValueError(f"Unknown activation: {activation}")


def output_sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def bce(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    y = y_true.reshape(-1, 1).astype(float)
    p = np.clip(probabilities.reshape(-1, 1), 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def forward_ann(
    X: np.ndarray, parameters: AnnParameters, activation: str
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    Z1 = X @ parameters.W1 + parameters.b1
    A1 = activate(Z1, activation)
    Z2 = A1 @ parameters.W2 + parameters.b2
    probability = output_sigmoid(Z2)
    cache = {"Z1": Z1, "A1": A1, "Z2": Z2, "P": probability}
    return cache, probability


def backward_ann(
    X: np.ndarray,
    y_true: np.ndarray,
    parameters: AnnParameters,
    cache: dict[str, np.ndarray],
    activation: str,
) -> dict[str, np.ndarray]:
    m = len(y_true)
    y = y_true.reshape(-1, 1).astype(float)
    dZ2 = (cache["P"] - y) / m
    dW2 = cache["A1"].T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)
    dA1 = dZ2 @ parameters.W2.T
    if activation == "relu":
        dZ1 = dA1 * (cache["Z1"] > 0.0)
    elif activation == "sigmoid":
        dZ1 = dA1 * cache["A1"] * (1.0 - cache["A1"])
    else:
        raise ValueError(f"Unknown activation: {activation}")
    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def update_gd(
    parameters: AnnParameters,
    gradients: dict[str, np.ndarray],
    learning_rate: float,
) -> AnnParameters:
    return AnnParameters(
        W1=parameters.W1 - learning_rate * gradients["W1"],
        b1=parameters.b1 - learning_rate * gradients["b1"],
        W2=parameters.W2 - learning_rate * gradients["W2"],
        b2=parameters.b2 - learning_rate * gradients["b2"],
    )


def update_adam(
    parameters: AnnParameters,
    gradients: dict[str, np.ndarray],
    state: dict[str, Any],
    learning_rate: float,
    epoch: int,
) -> AnnParameters:
    beta1 = 0.9
    beta2 = 0.999
    epsilon = 1e-8
    updated: dict[str, np.ndarray] = {}
    for name in ("W1", "b1", "W2", "b2"):
        gradient = gradients[name]
        state["m"][name] = beta1 * state["m"][name] + (1.0 - beta1) * gradient
        state["v"][name] = beta2 * state["v"][name] + (1.0 - beta2) * gradient**2
        m_hat = state["m"][name] / (1.0 - beta1**epoch)
        v_hat = state["v"][name] / (1.0 - beta2**epoch)
        updated[name] = getattr(parameters, name) - (
            learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)
        )
    return AnnParameters(**updated)


def train_ann(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    *,
    hidden_dim: int,
    activation: str,
    learning_rate: float,
    optimizer: str,
    epochs: int,
    seed: int,
) -> dict[str, Any]:
    parameters = initialize_ann(
        X_train.shape[1], hidden_dim, activation, seed=seed
    )
    _, initial_probability = forward_ann(
        X_train, parameters, activation
    )
    losses = [bce(y_train, initial_probability)]
    gradient_norms: list[float] = []
    adam_state: dict[str, Any] | None = None
    if optimizer == "adam":
        adam_state = {
            "m": {
                name: np.zeros_like(getattr(parameters, name))
                for name in ("W1", "b1", "W2", "b2")
            },
            "v": {
                name: np.zeros_like(getattr(parameters, name))
                for name in ("W1", "b1", "W2", "b2")
            },
        }

    finite = True
    for epoch in range(1, epochs + 1):
        cache, _ = forward_ann(X_train, parameters, activation)
        gradients = backward_ann(
            X_train, y_train, parameters, cache, activation
        )
        gradient_norm = float(
            np.sqrt(sum(np.sum(value * value) for value in gradients.values()))
        )
        gradient_norms.append(gradient_norm)
        if optimizer == "gd":
            parameters = update_gd(parameters, gradients, learning_rate)
        elif optimizer == "adam":
            assert adam_state is not None
            parameters = update_adam(
                parameters, gradients, adam_state, learning_rate, epoch
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer}")
        _, updated_probability = forward_ann(X_train, parameters, activation)
        current_loss = bce(y_train, updated_probability)
        losses.append(current_loss)
        if not np.isfinite(current_loss) or not np.isfinite(gradient_norm):
            finite = False
            break
    _, train_probability = forward_ann(X_train, parameters, activation)
    _, test_probability = forward_ann(X_test, parameters, activation)
    return {
        "parameters": parameters,
        "train_probability": train_probability.reshape(-1),
        "test_probability": test_probability.reshape(-1),
        "losses": np.asarray(losses, dtype=float),
        "gradient_norms": np.asarray(gradient_norms, dtype=float),
        "finite": finite,
        "completed_epochs": len(losses) - 1,
    }


def binary_metrics(
    y_true: np.ndarray, predictions: np.ndarray
) -> dict[str, float | int]:
    y_true = np.asarray(y_true).reshape(-1)
    predictions = np.asarray(predictions).reshape(-1)
    if y_true.shape != predictions.shape:
        raise AssertionError("Prediction and label shapes differ.")
    tn = int(np.sum((y_true == 0) & (predictions == 0)))
    fp = int(np.sum((y_true == 0) & (predictions == 1)))
    fn = int(np.sum((y_true == 1) & (predictions == 0)))
    tp = int(np.sum((y_true == 1) & (predictions == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "accuracy": (tn + tp) / len(y_true),
        "correct": tn + tp,
        "total": len(y_true),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
    }

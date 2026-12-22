"""A one-hidden-layer MLP implemented only with NumPy.

Architecture: input -> 16 ReLU units -> 1 sigmoid output.
Optimizer: full-batch gradient descent with binary cross-entropy.
No deep-learning framework or ready-made MLP class is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class InitialParameters:
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray

    def copy(self) -> "InitialParameters":
        return InitialParameters(
            W1=self.W1.copy(),
            b1=self.b1.copy(),
            W2=self.W2.copy(),
            b2=self.b2.copy(),
        )


def initialize_parameters(
    input_dim: int, hidden_dim: int, seed: int
) -> InitialParameters:
    """He-normal hidden weights and Xavier-uniform output weights."""
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0.0, np.sqrt(2.0 / input_dim), size=(input_dim, hidden_dim))
    b1 = np.zeros((1, hidden_dim), dtype=np.float64)
    limit = np.sqrt(6.0 / (hidden_dim + 1))
    W2 = rng.uniform(-limit, limit, size=(hidden_dim, 1))
    b2 = np.zeros((1, 1), dtype=np.float64)
    return InitialParameters(W1=W1, b1=b1, W2=W2, b2=b2)


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_clipped = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def binary_cross_entropy(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    p = np.clip(probabilities.reshape(-1, 1), 1e-12, 1.0 - 1e-12)
    y = y_true.reshape(-1, 1).astype(np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def forward(
    X: np.ndarray,
    parameters: InitialParameters,
) -> dict[str, np.ndarray]:
    Z1 = X @ parameters.W1 + parameters.b1
    A1 = relu(Z1)
    Z2 = A1 @ parameters.W2 + parameters.b2
    P = sigmoid(Z2)
    return {"Z1": Z1, "A1": A1, "Z2": Z2, "P": P}


def backward(
    X: np.ndarray,
    y_true: np.ndarray,
    parameters: InitialParameters,
    cache: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Manual backpropagation with gradients averaged over all rows."""
    m = X.shape[0]
    y = y_true.reshape(-1, 1).astype(np.float64)
    P = cache["P"]
    A1 = cache["A1"]

    dZ2 = (P - y) / m
    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)
    dA1 = dZ2 @ parameters.W2.T
    dZ1 = dA1 * (cache["Z1"] > 0.0)
    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def update_parameters(
    parameters: InitialParameters,
    gradients: dict[str, np.ndarray],
    learning_rate: float,
) -> InitialParameters:
    return InitialParameters(
        W1=parameters.W1 - learning_rate * gradients["W1"],
        b1=parameters.b1 - learning_rate * gradients["b1"],
        W2=parameters.W2 - learning_rate * gradients["W2"],
        b2=parameters.b2 - learning_rate * gradients["b2"],
    )


def train(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    initial: InitialParameters,
    learning_rate: float,
    epochs: int,
) -> dict[str, Any]:
    """Train once from the supplied shared initialization and retain every loss."""
    parameters = initial.copy()
    static_cache = forward(X_train, parameters)
    losses = [binary_cross_entropy(y_train, static_cache["P"])]
    grad_norms: list[float] = []
    finite = True
    completed_epochs = 0

    for epoch in range(1, epochs + 1):
        cache = forward(X_train, parameters)
        gradients = backward(X_train, y_train, parameters, cache)
        grad_norm = float(
            np.sqrt(sum(np.sum(value * value) for value in gradients.values()))
        )
        grad_norms.append(grad_norm)
        parameters = update_parameters(parameters, gradients, learning_rate)
        current_loss = binary_cross_entropy(
            y_train, forward(X_train, parameters)["P"]
        )
        losses.append(current_loss)
        completed_epochs = epoch
        if not np.isfinite(current_loss) or not np.isfinite(grad_norm):
            finite = False
            break

    train_probabilities = forward(X_train, parameters)["P"].reshape(-1)
    test_probabilities = forward(X_test, parameters)["P"].reshape(-1)
    return {
        "parameters": parameters,
        "losses": np.asarray(losses, dtype=float),
        "gradient_norms": np.asarray(grad_norms, dtype=float),
        "train_probabilities": train_probabilities,
        "test_probabilities": test_probabilities,
        "finite": finite,
        "completed_epochs": completed_epochs,
    }

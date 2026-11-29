
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
OUT = Path(__file__).resolve().parent / "outputs"

TERMS = ["Low", "Medium", "High"]

COMBOS = list(
    itertools.product(range(3), repeat=3)
)

LAMBDA = 1.0
MIN_SUPPORT = 1.0


# Load shared configuration
def config():

    return json.loads(
        (DATA / "mf_config.json").read_text()
    )


# Build membership functions for each fold
def fold_mfs(X):

    result = {}

    for col in X:

        a = float(X[col].min())
        c = float(X[col].max())
        b = (a + c) / 2

        result[col] = {
            "Low": [a, a, b],
            "Medium": [a, b, c],
            "High": [b, c, c]
        }

    return result


# Triangular membership function
def trimf(x, params):

    a, b, c = params

    left = (
        np.ones_like(x)
        if a == b
        else (x - a) / (b - a)
    )

    right = (
        np.ones_like(x)
        if b == c
        else (c - x) / (c - b)
    )

    return np.clip(
        np.minimum(left, right), 0, 1
    )


# Calculate firing strengths
def weights(X, mfs):

    mu = [
        [
            trimf(
                X[col].to_numpy(dtype=float),
                mfs[col][term]
            )
            for term in TERMS
        ]
        for col in X
    ]

    w = np.column_stack([
        np.minimum.reduce([
            mu[j][k]
            for j, k in enumerate(combo)
        ])
        for combo in COMBOS
    ])

    denominator = w.sum(axis=1, keepdims=True)

    if (denominator == 0).any():

        raise ValueError(
            "Uncovered samples: no active rule"
        )

    W = w / denominator

    return w, W


# Update low-support rules
def neighbor_fill(
    C, supports, reliable, fallback
):

    C = C.copy()

    for i in np.flatnonzero(~reliable):

        neighbors = [
            j
            for j in np.flatnonzero(reliable)
            if sum(
                abs(a - b)
                for a, b in zip(
                    COMBOS[i], COMBOS[j]
                )
            ) == 1
        ]

        if neighbors:

            C[i] = np.average(
                C[neighbors],
                axis=0,
                weights=supports[neighbors]
            )

        else:

            C[i] = fallback

    return C


# Construct first-order design matrix
def design(W, Z):

    return (
        W[:, :, None] * Z[:, None, :]
    ).reshape(len(W), -1)


# Train First-order Sugeno with Ridge
def fit(X, y, mfs):

    w, W = weights(X, mfs)

    supports = w.sum(axis=0)

    reliable = supports >= MIN_SUPPORT

    # Standardization using training data
    X_array = X.to_numpy(dtype=float)

    mean = X_array.mean(axis=0)
    scale = X_array.std(axis=0)

    scale[scale == 0] = 1

    X_normalized = (X_array - mean) / scale

    Z = np.column_stack([
        X_normalized,
        np.ones(len(X))
    ])

    # Initial consequent coefficients
    fallback = np.array([
        0.0, 0.0, 0.0, y.mean()
    ])

    prior = np.zeros((27, 4))

    prior[:, 3] = np.divide(
        w.T @ y,
        supports,
        out=np.full(27, y.mean()),
        where=supports > 0
    )

    prior = neighbor_fill(
        prior,
        supports,
        reliable,
        fallback
    )

    # Design matrix
    D = design(W, Z)

    mask = np.repeat(reliable, 4)

    flat = prior.ravel()

    A = D[:, mask]

    adjusted = (
        y - D[:, ~mask] @ flat[~mask]
    )

    # Anchored Ridge Regularization
    flat[mask] = np.linalg.solve(
        A.T @ A
        + LAMBDA * np.eye(mask.sum()),

        A.T @ adjusted
        + LAMBDA * flat[mask]
    )

    # Update low-support coefficients
    C = neighbor_fill(
        flat.reshape(27, 4),
        supports,
        reliable,
        fallback
    )

    return {
        "inputs": list(X.columns),
        "mfs": mfs,
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "coefficients": C.tolist(),
        "supports": supports.tolist(),
        "lambda_value": LAMBDA
    }


# Prediction
def predict(X, model):

    X = X[model["inputs"]]

    _, W = weights(X, model["mfs"])

    mean = np.array(model["mean"])
    scale = np.array(model["scale"])

    X_normalized = (
        X.to_numpy(dtype=float) - mean
    ) / scale

    Z = np.column_stack([
        X_normalized,
        np.ones(len(X))
    ])

    coefficients = np.array(
        model["coefficients"]
    ).ravel()

    return design(W, Z) @ coefficients


# Performance metrics
def metrics(y, p):

    return {
        "MAE": mean_absolute_error(y, p),

        "RMSE": np.sqrt(
            mean_squared_error(y, p)
        ),

        "R2": r2_score(y, p)
    }

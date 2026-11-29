import json
import numpy as np
import pandas as pd

from build_sugeno_rules import trimf, rule_distance
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


CONFIG_PATH = "data/processed/mf_config.json"
TRAIN_PATH = "data/processed/train.csv"

RULES_PATH = "src/sugeno/sugeno_rules.csv"
OUT_PATH = "src/sugeno/sugeno_ls_rules.csv"

MIN_SUPPORT = 1.0
TERMS = ["Low", "Medium", "High"]

def calculate_weights(X, inputs, mfs, rules):

    # Fuzzification
    mu = {
        col: {
            t: trimf(X[col], mfs[col][t])
            for t in TERMS
        }
        for col in inputs
    }

    # Calculate firing strengths
    weights = []

    for _, rule in rules.iterrows():

        w = np.minimum.reduce([
            mu[col][rule[col]]
            for col in inputs
        ])

        weights.append(w)

    weights = np.column_stack(weights)

    # Normalize firing strengths
    denominator = weights.sum(axis=1, keepdims=True)

    normalized_weights = np.divide(
        weights,
        denominator,
        out=np.zeros_like(weights),
        where=denominator > 0
    )

    return weights, normalized_weights
def main():

    with open(CONFIG_PATH) as f:
        cfg = json.load(f)

    inputs = cfg["inputs"]
    target = cfg["target"]
    mfs = cfg["mf_params_triangular"]

    train = pd.read_csv(TRAIN_PATH)
    rules = pd.read_csv(RULES_PATH)

    X = train[inputs]
    y = train[target].to_numpy()

    weights, W = calculate_weights(
        X, inputs, mfs, rules
    )

    print("Weight matrix shape:", weights.shape)
    print("Normalized matrix shape:", W.shape)

    print("Matrix rank:", np.linalg.matrix_rank(W))

    print("First 5 row sums:",
          W.sum(axis=1)[:5])

    print("Inactive rules:",
          (weights.sum(axis=0) == 0).sum())

    
    # Calculate rule supports
    supports = weights.sum(axis=0)

    reliable_mask = supports >= MIN_SUPPORT

    # Initial consequents from Weighted Mean model
    consequents = rules["consequent"].to_numpy(
        dtype=float
    ).copy()

    # Contribution of low-support rules
    fixed_contribution = (
        W[:, ~reliable_mask]
        @ consequents[~reliable_mask]
    )

    # Least Squares for reliable rules
    coefficients, residuals, rank, singular_values = (
        np.linalg.lstsq(
            W[:, reliable_mask],
            y - fixed_contribution,
            rcond=None
        )
    )

    consequents[reliable_mask] = coefficients
    

    print("\nReliable rules:", reliable_mask.sum())
    print("Least Squares rank:", rank)

    print("Minimum LS consequent:", coefficients.min())
    print("Maximum LS consequent:", coefficients.max())

    rules["wm_consequent"] = rules["consequent"]

    rules["consequent"] = consequents

    print("\n--- Consequent Comparison ---")

    print(
        rules[
            inputs + [
                "support",
                "wm_consequent",
                "consequent"
            ]
        ].round(3).to_string(index=False)
    )
        # Update low-support rules using LS neighbors
    reliable_rules = rules[
        reliable_mask
    ].copy()

    rules["method"] = "least_squares"

    for idx, row in rules.iterrows():

        if reliable_mask[idx]:
            continue

        current_rule = tuple(
            row[col] for col in inputs
        )

        neighbors = reliable_rules[
            reliable_rules.apply(
                lambda r: rule_distance(
                    current_rule,
                    tuple(r[col] for col in inputs)
                ) == 1,
                axis=1
            )
        ]

        if not neighbors.empty:

            rules.at[idx, "consequent"] = np.average(
                neighbors["consequent"],
                weights=neighbors["support"]
            )

            rules.at[idx, "method"] = "neighbor"

        else:

            rules.at[idx, "consequent"] = y.mean()

            rules.at[idx, "method"] = "global_mean"

        # Compare training performance
    y_pred_wm = W @ rules["wm_consequent"].to_numpy()

    y_pred_ls = W @ rules["consequent"].to_numpy()

    for name, pred in [
        ("Weighted Mean", y_pred_wm),
        ("Least Squares", y_pred_ls)
    ]:

        print(f"\n--- {name} Training Performance ---")

        print(f"MAE: {mean_absolute_error(y, pred):.4f}")

        print(f"RMSE: {np.sqrt(mean_squared_error(y, pred)):.4f}")

        print(f"R2: {r2_score(y, pred):.4f}")
        rules.to_csv(OUT_PATH, index=False)

    print("\nRules saved to:", OUT_PATH)

    print("Missing consequents:",
          rules["consequent"].isna().sum())
    
if __name__ == "__main__":
    main()
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from build_sugeno_rules import rule_distance
from sugeno_least_squares import calculate_weights

CONFIG_PATH = "data/processed/mf_config.json"
TRAIN_PATH = "data/processed/train.csv"

RULES_PATH = "src/sugeno/sugeno_rules.csv"
OUT_PATH = "src/sugeno/sugeno_ridge_rules.csv"

MIN_SUPPORT = 1.0
LAMBDA = 1.0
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

    supports = weights.sum(axis=0)

    reliable_mask = supports >= MIN_SUPPORT

    wm_consequents = rules["consequent"].to_numpy(
        dtype=float
    ).copy()

    print("Training samples:", len(X))
    print("Total rules:", len(rules))
    print("Reliable rules:", reliable_mask.sum())
    print("Low-support rules:", (~reliable_mask).sum())
    print("Lambda:", LAMBDA)

    # Separate reliable rules
    W_reliable = W[:, reliable_mask]

    # Contribution of low-support rules
    fixed_contribution = (
        W[:, ~reliable_mask]
        @ wm_consequents[~reliable_mask]
    )

    y_adjusted = y - fixed_contribution

    # Initial consequent values
    C_initial = wm_consequents[reliable_mask]

    # Ridge optimization
    A = (
        W_reliable.T @ W_reliable
        + LAMBDA * np.eye(reliable_mask.sum())
    )

    b = (
        W_reliable.T @ y_adjusted
        + LAMBDA * C_initial
    )

    coefficients = np.linalg.solve(A, b)

    # Update consequent values
    consequents = wm_consequents.copy()
    consequents[reliable_mask] = coefficients

    print("\nMinimum Ridge consequent:", coefficients.min())
    print("Maximum Ridge consequent:", coefficients.max())

    rules["wm_consequent"] = wm_consequents
    rules["consequent"] = consequents

    rules["difference"] = (
        rules["consequent"] - rules["wm_consequent"]
    )

    print("\n--- Ridge Consequent Comparison ---")

    print(
        rules[
            inputs + [
                "support",
                "wm_consequent",
                "consequent",
                "difference"
            ]
        ].round(3).to_string(index=False)
    )
    # Update low-support rules
    reliable_rules = rules[reliable_mask].copy()

    rules["method"] = "ridge"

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

    rules["difference"] = (
        rules["consequent"] - rules["wm_consequent"]
    )
        # Load Least Squares consequents
    ls_rules = pd.read_csv(
        "src/sugeno/sugeno_ls_rules.csv"
    )

    # Match the rule order
    ls_aligned = rules[inputs].merge(
        ls_rules[inputs + ["consequent"]],
        on=inputs,
        how="left",
        validate="one_to_one"
    )

    # Predictions
    y_pred_wm = W @ wm_consequents

    y_pred_ls = W @ ls_aligned["consequent"].to_numpy()

    y_pred_ridge = W @ rules["consequent"].to_numpy()

    # Performance comparison
    results = []

    for name, pred in [
        ("Weighted Mean", y_pred_wm),
        ("Least Squares", y_pred_ls),
        ("Ridge", y_pred_ridge)
    ]:

        results.append({
            "Method": name,
            "MAE": mean_absolute_error(y, pred),
            "RMSE": np.sqrt(mean_squared_error(y, pred)),
            "R2": r2_score(y, pred)
        })

    results_df = pd.DataFrame(results)

    print("\n--- Training Performance Comparison ---")
    print(results_df.round(4).to_string(index=False))
    rules.to_csv(OUT_PATH, index=False)

    print("\nRules saved to:", OUT_PATH)

    print("Missing consequents:",
          rules["consequent"].isna().sum())
if __name__ == "__main__":
    main()
import json
import numpy as np
import pandas as pd

from sklearn.model_selection import KFold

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

MIN_SUPPORT = 1.0
LAMBDA = 1.0
N_SPLITS = 5
RANDOM_STATE = 42

def build_fold_mfs(X_train, inputs):

    mfs = {}

    for col in inputs:

        minimum = float(X_train[col].min())
        maximum = float(X_train[col].max())
        midpoint = (minimum + maximum) / 2

        mfs[col] = {
            "Low": [minimum, minimum, midpoint],
            "Medium": [minimum, midpoint, maximum],
            "High": [midpoint, maximum, maximum]
        }

    return mfs
def update_low_support(
    rules, inputs, supports,
    consequents, reliable_mask, y
):

    consequents = consequents.copy()

    for i in np.where(~reliable_mask)[0]:

        current_rule = tuple(
            rules.iloc[i][col] for col in inputs
        )

        neighbors = []

        for j in np.where(reliable_mask)[0]:

            neighbor_rule = tuple(
                rules.iloc[j][col] for col in inputs
            )

            if rule_distance(
                current_rule, neighbor_rule
            ) == 1:

                neighbors.append(j)

        if neighbors:

            consequents[i] = np.average(
                consequents[neighbors],
                weights=supports[neighbors]
            )

        else:

            consequents[i] = y.mean()

    return consequents
def fit_weighted_mean(
    rules, inputs, weights, y
):

    supports = weights.sum(axis=0)

    reliable_mask = supports >= MIN_SUPPORT

    consequents = np.divide(
        weights.T @ y,
        supports,
        out=np.full(len(rules), np.nan),
        where=supports > 0
    )

    consequents = update_low_support(
        rules,
        inputs,
        supports,
        consequents,
        reliable_mask,
        y
    )

    return consequents
def calculate_metrics(y_true, y_pred):

    return {
        "MAE": mean_absolute_error(
            y_true, y_pred
        ),

        "RMSE": np.sqrt(
            mean_squared_error(y_true, y_pred)
        ),

        "R2": r2_score(
            y_true, y_pred
        )
    }
def fit_least_squares(
    rules, inputs, weights, W, y, C_wm
):

    supports = weights.sum(axis=0)

    reliable_mask = supports >= MIN_SUPPORT

    consequents = C_wm.copy()

    W_reliable = W[:, reliable_mask]

    fixed_contribution = (
        W[:, ~reliable_mask]
        @ C_wm[~reliable_mask]
    )

    y_adjusted = y - fixed_contribution

    coefficients, _, _, _ = np.linalg.lstsq(
        W_reliable,
        y_adjusted,
        rcond=None
    )

    consequents[reliable_mask] = coefficients

    consequents = update_low_support(
        rules,
        inputs,
        supports,
        consequents,
        reliable_mask,
        y
    )

    return consequents
def fit_least_squares(
    rules, inputs, weights, W, y, C_wm
):

    supports = weights.sum(axis=0)

    reliable_mask = supports >= MIN_SUPPORT

    consequents = C_wm.copy()

    W_reliable = W[:, reliable_mask]

    fixed_contribution = (
        W[:, ~reliable_mask]
        @ C_wm[~reliable_mask]
    )

    y_adjusted = y - fixed_contribution

    coefficients, _, _, _ = np.linalg.lstsq(
        W_reliable,
        y_adjusted,
        rcond=None
    )

    consequents[reliable_mask] = coefficients

    consequents = update_low_support(
        rules,
        inputs,
        supports,
        consequents,
        reliable_mask,
        y
    )

    return consequents
def fit_ridge(
    rules, inputs, weights, W, y, C_wm
):

    supports = weights.sum(axis=0)

    reliable_mask = supports >= MIN_SUPPORT

    consequents = C_wm.copy()

    W_reliable = W[:, reliable_mask]

    fixed_contribution = (
        W[:, ~reliable_mask]
        @ C_wm[~reliable_mask]
    )

    y_adjusted = y - fixed_contribution

    C_initial = C_wm[reliable_mask]

    A = (
        W_reliable.T @ W_reliable
        + LAMBDA * np.eye(reliable_mask.sum())
    )

    b = (
        W_reliable.T @ y_adjusted
        + LAMBDA * C_initial
    )

    coefficients = np.linalg.solve(A, b)

    consequents[reliable_mask] = coefficients

    consequents = update_low_support(
        rules,
        inputs,
        supports,
        consequents,
        reliable_mask,
        y
    )

    return consequents

def main():

    with open(CONFIG_PATH) as f:
        cfg = json.load(f)

    inputs = cfg["inputs"]
    target = cfg["target"]

    train = pd.read_csv(TRAIN_PATH)

    # Use only rule antecedents
    rules = pd.read_csv(RULES_PATH)[inputs].copy()

    X = train[inputs]
    y = train[target].to_numpy()

    kfold = KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    all_results = []

    for fold, (train_idx, val_idx) in enumerate(
        kfold.split(X), start=1
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y[train_idx]
        y_val = y[val_idx]

        print(f"\n--- Fold {fold} ---")
        print("Training samples:", len(X_train))
        print("Validation samples:", len(X_val))

        overlap = np.intersect1d(train_idx, val_idx)

        print("Overlapping samples:", len(overlap))

            # Build membership functions
        mfs = build_fold_mfs(X_train, inputs)

        # Training weights
        weights_train, W_train = calculate_weights(
            X_train, inputs, mfs, rules
        )

        # Validation weights
        weights_val, W_val = calculate_weights(
            X_val, inputs, mfs, rules
        )

        # Calculate supports using training data only
        supports = weights_train.sum(axis=0)

        reliable_mask = supports >= MIN_SUPPORT

        print("Training matrix:", W_train.shape)
        print("Validation matrix:", W_val.shape)

        print("Reliable rules:", reliable_mask.sum())
        print("Low-support rules:", (~reliable_mask).sum())

        print(
            "Uncovered training samples:",
            (W_train.sum(axis=1) == 0).sum()
        )

        print(
            "Uncovered validation samples:",
            (W_val.sum(axis=1) == 0).sum()
        )
                # Check uncovered samples
        if (
            (W_train.sum(axis=1) == 0).any()
            or (W_val.sum(axis=1) == 0).any()
        ):
            raise ValueError(
                f"Uncovered samples in Fold {fold}"
            )

        # Train Weighted Mean
        C_wm = fit_weighted_mean(
            rules,
            inputs,
            weights_train,
            y_train
        )

        # Predictions
        y_pred_train = W_train @ C_wm

        y_pred_val = W_val @ C_wm

        # Calculate metrics
        train_metrics = calculate_metrics(
            y_train, y_pred_train
        )

        val_metrics = calculate_metrics(
            y_val, y_pred_val
        )

        print("\n--- Weighted Mean ---")

        for metric in ["MAE", "RMSE", "R2"]:

            print(
                f"{metric}: "
                f"Train = {train_metrics[metric]:.4f} | "
                f"Validation = {val_metrics[metric]:.4f}"
            )
                    # Train Least Squares
        C_ls = fit_least_squares(
            rules,
            inputs,
            weights_train,
            W_train,
            y_train,
            C_wm
        )

        # Predictions
        y_pred_train_ls = W_train @ C_ls
        y_pred_val_ls = W_val @ C_ls

        # Calculate metrics
        train_metrics_ls = calculate_metrics(
            y_train, y_pred_train_ls
        )

        val_metrics_ls = calculate_metrics(
            y_val, y_pred_val_ls
        )

        print("\n--- Least Squares ---")

        for metric in ["MAE", "RMSE", "R2"]:

            print(
                f"{metric}: "
                f"Train = {train_metrics_ls[metric]:.4f} | "
                f"Validation = {val_metrics_ls[metric]:.4f}"
            )
                    # Train Ridge
        C_ridge = fit_ridge(
            rules,
            inputs,
            weights_train,
            W_train,
            y_train,
            C_wm
        )

        # Predictions
        y_pred_train_ridge = W_train @ C_ridge
        y_pred_val_ridge = W_val @ C_ridge

        # Calculate metrics
        train_metrics_ridge = calculate_metrics(
            y_train, y_pred_train_ridge
        )

        val_metrics_ridge = calculate_metrics(
            y_val, y_pred_val_ridge
        )

        print("\n--- Ridge ---")

        for metric in ["MAE", "RMSE", "R2"]:

            print(
                f"{metric}: "
                f"Train = {train_metrics_ridge[metric]:.4f} | "
                f"Validation = {val_metrics_ridge[metric]:.4f}"
            )
            models = [
            ("Weighted Mean", train_metrics,
             val_metrics),

            ("Least Squares", train_metrics_ls,
             val_metrics_ls),

            ("Ridge", train_metrics_ridge,
             val_metrics_ridge)
        ]

        for name, tr, val in models:

            all_results.append({
                "Fold": fold,
                "Method": name,
                "Train_MAE": tr["MAE"],
                "Val_MAE": val["MAE"],
                "Train_RMSE": tr["RMSE"],
                "Val_RMSE": val["RMSE"],
                "Train_R2": tr["R2"],
                "Val_R2": val["R2"],
                "R2_Gap": tr["R2"] - val["R2"]
            })
        results_df = pd.DataFrame(all_results)

    summary = results_df.groupby("Method").agg(
        Train_MAE=("Train_MAE", "mean"),
        Val_MAE=("Val_MAE", "mean"),
        Train_RMSE=("Train_RMSE", "mean"),
        Val_RMSE=("Val_RMSE", "mean"),
        Train_R2=("Train_R2", "mean"),
        Val_R2=("Val_R2", "mean"),
        Val_R2_STD=("Val_R2", "std"),
        Val_RMSE_STD=("Val_RMSE", "std"),
        R2_Gap=("R2_Gap", "mean")
    )

    print("\n--- Final Cross-Validation Results ---")

    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
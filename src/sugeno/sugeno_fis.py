import json
import numpy as np
import pandas as pd

from build_sugeno_rules import trimf
import time

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

CONFIG_PATH = "data/processed/mf_config.json"
RULES_PATH = "src/sugeno/sugeno_ridge_rules.csv"
TEST_PATH = "data/processed/test.csv"

class SugenoFIS:

    def __init__(self):

        with open(CONFIG_PATH) as f:
            cfg = json.load(f)

        self.inputs = cfg["inputs"]
        self.target = cfg["target"]
        self.mfs = cfg["mf_params_triangular"]

        self.rules = pd.read_csv(RULES_PATH)

        self.consequents = (
            self.rules["consequent"].to_numpy()
        )

    def predict(self, X):

        X = X[self.inputs]

        # Fuzzification
        mu = {
            col: {
                t: trimf(X[col], self.mfs[col][t])
                for t in ["Low", "Medium", "High"]
            }
            for col in self.inputs
        }

        # Calculate firing strengths
        weights = []

        for _, rule in self.rules.iterrows():

            w = np.minimum.reduce([
                mu[col][rule[col]]
                for col in self.inputs
            ])

            weights.append(w)

        weights = np.column_stack(weights)

        # Weighted average
        numerator = weights @ self.consequents
        denominator = weights.sum(axis=1)

        predictions = np.divide(
            numerator,
            denominator,
            out=np.full(len(X), np.nan),
            where=denominator > 0
        )

        return predictions

if __name__ == "__main__":

    model = SugenoFIS()

    test = pd.read_csv(TEST_PATH)

    X_test = test[model.inputs]
    y_test = test[model.target]

       # Measure prediction time
    start_time = time.perf_counter()

    y_pred = model.predict(X_test)

    end_time = time.perf_counter()

    total_time = end_time - start_time

    avg_time_ms = (total_time / len(X_test)) * 1000

    results = pd.DataFrame({
        "Actual": y_test.to_numpy(),
        "Predicted": y_pred
    })

    print(results.head(10).round(3))

    print("\nTotal predictions:", len(y_pred))
    print("Missing predictions:", np.isnan(y_pred).sum())

        # Performance metrics
    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    r2 = r2_score(y_test, y_pred)

    print("\n--- Sugeno Performance ---")

    print(f"MAE: {mae:.4f} dB")
    print(f"RMSE: {rmse:.4f} dB")
    print(f"R2: {r2:.4f}")

    print(f"Total execution time: {total_time:.6f} s")

    print(f"Average execution time: {avg_time_ms:.6f} ms")

    results = X_test.reset_index(drop=True).copy()

    results["Actual"] = y_test.to_numpy()
    results["Predicted"] = y_pred

    results["Residual"] = (
        results["Actual"] - results["Predicted"]
    )

    results.to_csv(
        "src/sugeno/sugeno_test_predictions.csv",
        index=False
    )

    print("\nTest predictions saved successfully.")


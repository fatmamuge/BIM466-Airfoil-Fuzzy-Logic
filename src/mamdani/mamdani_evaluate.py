import os
import sys
import time
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mamdani_fis import MamdaniFIS

TEST_PATH = "data/processed/test.csv"
PREDICTIONS_PATH = "src/mamdani/mamdani_test_predictions.csv"


def main():
    # evaluate the Mamdani FIS on the test set (same procedure as Sugeno)
    model = MamdaniFIS()

    test = pd.read_csv(TEST_PATH)

    X_test = test[model.inputs]
    y_test = test[model.target]

    # measure prediction time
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

    # performance metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("\n--- Mamdani Performance ---")
    print(f"MAE: {mae:.4f} dB")
    print(f"RMSE: {rmse:.4f} dB")
    print(f"R2: {r2:.4f}")
    print(f"Total execution time: {total_time:.6f} s")
    print(f"Average execution time: {avg_time_ms:.6f} ms")

    # save test predictions with inputs and residuals
    results = X_test.reset_index(drop=True).copy()
    results["Actual"] = y_test.to_numpy()
    results["Predicted"] = y_pred
    results["Residual"] = results["Actual"] - results["Predicted"]

    results.to_csv(PREDICTIONS_PATH, index=False)
    print("\nTest predictions saved successfully.")


if __name__ == "__main__":
    main()

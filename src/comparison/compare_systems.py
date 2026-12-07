import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

MAMDANI_PATH = "src/mamdani/mamdani_test_predictions.csv"
SUGENO_PATH = "src/sugeno/sugeno_test_predictions.csv"
OUTPUT_DIR = Path("src/comparison/outputs")

INPUTS = ["Frequency", "Angle_of_attack", "Free_stream_velocity"]
N_SAMPLES = 10
LARGE_ERROR_DB = 15.0

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_predictions():
    # load test predictions of both systems and check that they use the same samples
    mamdani = pd.read_csv(MAMDANI_PATH)
    sugeno = pd.read_csv(SUGENO_PATH)

    same_rows = np.allclose(
        mamdani[INPUTS + ["Actual"]].to_numpy(),
        sugeno[INPUTS + ["Actual"]].to_numpy()
    )
    if len(mamdani) != len(sugeno) or not same_rows:
        raise ValueError("Mamdani and Sugeno predictions do not use the same test samples.")

    data = mamdani[INPUTS + ["Actual"]].copy()
    data["Mamdani"] = mamdani["Predicted"]
    data["Sugeno"] = sugeno["Predicted"]
    return data


def accuracy_metrics(data):
    # MAE, RMSE and R2 of both systems on the test set (Table 7.1, without timing)
    rows = []
    for system in ["Mamdani", "Sugeno"]:
        rows.append({
            "System": system,
            "MAE (dB)": mean_absolute_error(data["Actual"], data[system]),
            "RMSE (dB)": np.sqrt(mean_squared_error(data["Actual"], data[system])),
            "R2": r2_score(data["Actual"], data[system])
        })
    return pd.DataFrame(rows)


def sample_predictions(data):
    # ten samples at equally spaced percentiles (5th to 95th) of the actual level (Table 7.2)
    ordered = data.sort_values("Actual").reset_index(drop=True)
    percentiles = np.linspace(0.05, 0.95, N_SAMPLES)
    positions = [int(round(q * (len(ordered) - 1))) for q in percentiles]

    samples = ordered.iloc[positions].copy()
    samples.insert(0, "Percentile", (percentiles * 100).round().astype(int))
    samples["Mamdani error"] = (samples["Actual"] - samples["Mamdani"]).abs()
    samples["Sugeno error"] = (samples["Actual"] - samples["Sugeno"]).abs()
    return samples.reset_index(drop=True)


def error_characteristics(data):
    # prediction range and residual statistics of both systems (Table 7.3)
    rows = []
    for system in ["Mamdani", "Sugeno"]:
        residual = data["Actual"] - data[system]
        rows.append({
            "System": system,
            "Prediction min (dB)": data[system].min(),
            "Prediction max (dB)": data[system].max(),
            "Mean residual (dB)": residual.mean(),
            "Largest absolute error (dB)": residual.abs().max(),
            f"Errors above {LARGE_ERROR_DB:.0f} dB": int((residual.abs() > LARGE_ERROR_DB).sum())
        })
    return pd.DataFrame(rows)


def main():
    data = load_predictions()
    print("Test samples:", len(data))
    print(f"Actual range: {data['Actual'].min():.2f} - {data['Actual'].max():.2f} dB")

    metrics = accuracy_metrics(data)
    samples = sample_predictions(data)
    errors = error_characteristics(data)

    print("\n--- Accuracy metrics (Table 7.1) ---")
    print(metrics.round(4).to_string(index=False))

    print("\n--- Representative sample predictions (Table 7.2) ---")
    print(samples.round(2).to_string(index=False))
    smaller = (samples["Sugeno error"] < samples["Mamdani error"]).sum()
    print(f"Sugeno has the smaller error in {smaller} of {N_SAMPLES} samples.")

    print("\n--- Error characteristics (Table 7.3) ---")
    print(errors.round(2).to_string(index=False))

    metrics.round(4).to_csv(OUTPUT_DIR / "accuracy_metrics.csv", index=False)
    samples.round(2).to_csv(OUTPUT_DIR / "sample_predictions.csv", index=False)
    errors.round(2).to_csv(OUTPUT_DIR / "error_characteristics.csv", index=False)

    print("\nTables saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

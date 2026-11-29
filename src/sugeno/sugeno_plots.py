import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PREDICTIONS_PATH = "src/sugeno/sugeno_test_predictions.csv"
FIGURES_DIR = Path("figures/sugeno")

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
def plot_actual_vs_predicted(results):

    actual = results["Actual"]
    predicted = results["Predicted"]

    lower = min(actual.min(), predicted.min())
    upper = max(actual.max(), predicted.max())

    plt.figure(figsize=(7, 7))

    plt.scatter(
        actual,
        predicted,
        color="royalblue",
        alpha=0.6,
        s=25,
        label="Sugeno Predictions"
    )

    plt.plot(
        [lower, upper],
        [lower, upper],
        "r--",
        label="Ideal Prediction"
    )

    plt.xlabel("Actual Sound Pressure Level (dB)")
    plt.ylabel("Predicted Sound Pressure Level (dB)")
    plt.title("Sugeno FIS - Actual vs. Predicted")

    plt.xlim(lower - 1, upper + 1)
    plt.ylim(lower - 1, upper + 1)
    plt.gca().set_aspect("equal", adjustable="box")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "sugeno_actual_vs_predicted.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

def plot_residuals(results):

    predicted = results["Predicted"]
    residuals = results["Residual"]

    plt.figure(figsize=(8, 6))

    plt.scatter(
        predicted,
        residuals,
        color="royalblue",
        alpha=0.6,
        s=25
    )

    plt.axhline(
        y=0,
        color="red",
        linestyle="--",
        label="Zero Residual"
    )

    plt.xlabel("Predicted Sound Pressure Level (dB)")
    plt.ylabel("Residual (dB)")
    plt.title("Sugeno FIS - Residual Plot")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "sugeno_residual_plot.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()
def main():

    results = pd.read_csv(PREDICTIONS_PATH)

    print("Total test samples:", len(results))

    plot_actual_vs_predicted(results)
    plot_residuals(results)

    print("Actual vs. Predicted plot saved.")
    print("Residual plot saved.")
    print("Figures directory:", FIGURES_DIR)


if __name__ == "__main__":
    main()
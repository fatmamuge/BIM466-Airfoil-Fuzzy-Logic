
from first_order_model import *

import argparse
import time
import matplotlib.pyplot as plt


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--final",
        action="store_true",
        help="Run only after model selection using CV"
    )

    args = parser.parse_args()

    if not args.final:

        parser.error(
            "Select the model using CV "
            "before passing --final"
        )

    cfg = config()

    # Load trained model
    model = json.loads(
        (OUT / "first_order_parameters.json")
        .read_text()
    )

    # Load test data
    data = pd.read_csv(DATA / "test.csv")

    X = data[cfg["inputs"]]
    y = data[cfg["target"]].to_numpy()

    # Measure prediction time
    start = time.perf_counter()

    p = predict(X, model)

    elapsed = time.perf_counter() - start

    # Performance metrics
    result = metrics(y, p)

    result["Batch_seconds"] = elapsed

    result["Average_ms"] = (
        elapsed / len(y) * 1000
    )

    print("\n--- First-order Test Performance ---")

    print(f"MAE: {result['MAE']:.4f} dB")
    print(f"RMSE: {result['RMSE']:.4f} dB")
    print(f"R2: {result['R2']:.4f}")

    print(
        f"Total execution time: "
        f"{elapsed:.6f} s"
    )

    print(
        f"Average execution time: "
        f"{result['Average_ms']:.6f} ms"
    )

    print("Total predictions:", len(p))
    print("Missing predictions:", np.isnan(p).sum())

    # Save predictions
    df = X.copy()

    df["Actual"] = y
    df["Predicted"] = p
    df["Residual"] = y - p

    df.to_csv(
        OUT / "first_order_test_predictions.csv",
        index=False
    )

    pd.DataFrame([result]).to_csv(
        OUT / "first_order_test_metrics.csv",
        index=False
    )

    print("\n--- First 10 Test Samples ---")

    print(
        df.head(10)
        .round(3)
        .to_string(index=False)
    )

    # Create separate figures directory
    figdir = ROOT / "figures/sugeno_first_order"

    figdir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Actual vs. Predicted
    lo = min(y.min(), p.min())
    hi = max(y.max(), p.max())

    plt.figure(figsize=(7, 7))

    plt.scatter(
        y, p,
        alpha=0.6,
        s=25
    )

    plt.plot(
        [lo, hi],
        [lo, hi],
        "r--"
    )

    plt.xlabel(
        "Actual Sound Pressure Level (dB)"
    )

    plt.ylabel(
        "Predicted Sound Pressure Level (dB)"
    )

    plt.title(
        "First-order Sugeno - Actual vs. Predicted"
    )

    plt.xlim(lo - 1, hi + 1)
    plt.ylim(lo - 1, hi + 1)

    plt.gca().set_aspect("equal")

    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        figdir / "first_order_actual_vs_predicted.png",
        dpi=300
    )

    plt.close()

    # Residual plot
    plt.figure(figsize=(8, 6))

    plt.scatter(
        p,
        y - p,
        alpha=0.6,
        s=25
    )

    plt.axhline(
        0,
        color="red",
        linestyle="--"
    )

    plt.xlabel(
        "Predicted Sound Pressure Level (dB)"
    )

    plt.ylabel("Residual (dB)")

    plt.title(
        "First-order Sugeno - Residual Plot"
    )

    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        figdir / "first_order_residual_plot.png",
        dpi=300
    )

    plt.close()

    print("\nPredictions and figures saved.")


if __name__ == "__main__":
    main()

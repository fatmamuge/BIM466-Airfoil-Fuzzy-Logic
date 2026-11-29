
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sugeno_fis import SugenoFIS


CONFIG_PATH = "data/processed/mf_config.json"

FIGURES_DIR = Path("figures/sugeno")

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

GRID_SIZE = 100


# Create input-output surface
def plot_surface(
    model,
    ranges,
    x_col,
    y_col,
    fixed_col,
    fixed_value,
    filename
):

    # Input ranges
    x_values = np.linspace(
        ranges[x_col]["min"],
        ranges[x_col]["max"],
        GRID_SIZE
    )

    y_values = np.linspace(
        ranges[y_col]["min"],
        ranges[y_col]["max"],
        GRID_SIZE
    )

    # Create mesh grid
    X, Y = np.meshgrid(x_values, y_values)

    # Construct model inputs
    grid_data = pd.DataFrame({
        x_col: X.ravel(),
        y_col: Y.ravel(),
        fixed_col: fixed_value
    })

    grid_data = grid_data[model.inputs]

    # Predict output values
    predictions = model.predict(grid_data)

    Z = predictions.reshape(X.shape)

    # Create 3D surface
    fig = plt.figure(figsize=(10, 7))

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    surface = ax.plot_surface(
        X,
        Y,
        Z,
        cmap="viridis",
        edgecolor="none",
        antialiased=True
    )

    labels = {
        "Frequency": "Frequency (Hz)",
        "Angle_of_attack": "Angle of Attack (deg)",
        "Free_stream_velocity": "Free Stream Velocity (m/s)"
    }

    ax.set_xlabel(
        labels[x_col],
        labelpad=10
    )

    ax.set_ylabel(
        labels[y_col],
        labelpad=10
    )

    ax.set_zlabel(
        "Predicted Sound Pressure Level (dB)",
        labelpad=10
    )

    ax.set_title(
        "Zero-order Sugeno Ridge - Input-Output Surface\n"
        f"Fixed {labels[fixed_col]} = {fixed_value}",
        pad=20
    )

    ax.view_init(
        elev=30,
        azim=-135
    )

    fig.colorbar(
        surface,
        ax=ax,
        shrink=0.65,
        pad=0.12,
        label="Sound Pressure Level (dB)"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Surface information
    print("\nSurface:", filename)
    print("Grid shape:", Z.shape)
    print("Total predictions:", Z.size)
    print("Missing predictions:", np.isnan(Z).sum())

    print(
        f"Prediction range: "
        f"{np.nanmin(Z):.2f} - "
        f"{np.nanmax(Z):.2f} dB"
    )


def main():

    # Load trained Sugeno model
    model = SugenoFIS()

    # Load training-based input ranges
    with open(CONFIG_PATH) as f:
        cfg = json.load(f)

    ranges = cfg["universe_of_discourse"]

    # Surface 1
    plot_surface(
        model=model,
        ranges=ranges,
        x_col="Frequency",
        y_col="Angle_of_attack",
        fixed_col="Free_stream_velocity",
        fixed_value=51.5,
        filename="sugeno_surface_frequency_angle.png"
    )

    # Surface 2
    plot_surface(
        model=model,
        ranges=ranges,
        x_col="Frequency",
        y_col="Free_stream_velocity",
        fixed_col="Angle_of_attack",
        fixed_value=11.1,
        filename="sugeno_surface_frequency_velocity.png"
    )

    print("\nBoth surface plots saved successfully.")


if __name__ == "__main__":
    main()

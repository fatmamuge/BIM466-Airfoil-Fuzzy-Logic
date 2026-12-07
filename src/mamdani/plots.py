import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_rules import trimf, TRAIN_PATH
from mamdani_fis import MamdaniFIS

FIG_DIR = "figures/mamdani"
GRID_SIZE = 60  # points per axis for surface plots

os.makedirs(FIG_DIR, exist_ok=True)


def plot_output_mfs(fis):
    # output membership functions of the Mamdani system
    fig, ax = plt.subplots(figsize=(10, 5))
    for term, params in fis.out_mfs.items():
        y_vals = trimf(fis.y_grid, params)
        ax.plot(fis.y_grid, y_vals, linewidth=2, label=f"{term} {params}")
        ax.fill_between(fis.y_grid, y_vals, alpha=0.08)
    ax.set_title("Mamdani Output Membership Functions (Sound Pressure Level)", fontweight="bold")
    ax.set_xlabel("Sound pressure level (dB)")
    ax.set_ylabel("Membership Degree")
    ax.set_ylim(-0.05, 1.1)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/mamdani_output_mfs.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_surface(fis, x_col, y_col, fixed_values, file_name):
    # input-output surface for two inputs, third input fixed at its training median
    x = np.linspace(fis.ranges[x_col]["min"], fis.ranges[x_col]["max"], GRID_SIZE)
    y = np.linspace(fis.ranges[y_col]["min"], fis.ranges[y_col]["max"], GRID_SIZE)
    xx, yy = np.meshgrid(x, y)

    fixed_col = [c for c in fis.inputs if c not in (x_col, y_col)][0]
    X = pd.DataFrame({x_col: xx.ravel(), y_col: yy.ravel()})
    X[fixed_col] = fixed_values[fixed_col]
    zz = fis.predict(X[fis.inputs]).reshape(xx.shape)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(xx, yy, zz, cmap="viridis", edgecolor="none", alpha=0.95)
    ax.set_xlabel(x_col.replace("_", " "))
    ax.set_ylabel(y_col.replace("_", " "))
    ax.set_zlabel("Predicted SPL (dB)")
    ax.set_title(
        f"Mamdani Surface: {x_col.replace('_', ' ')} vs {y_col.replace('_', ' ')}\n"
        f"({fixed_col.replace('_', ' ')} fixed at {fixed_values[fixed_col]})",
        fontweight="bold",
    )
    fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.1, label="Predicted SPL (dB)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/{file_name}", dpi=150, bbox_inches="tight")
    plt.close()


def plot_rule_table(fis):
    # rule base as a table figure (filled rules are marked with *)
    rules = fis.rules
    cell_text = [
        [
            r["rule"],
            r["Frequency"],
            r["Angle_of_attack"],
            r["Free_stream_velocity"],
            r["consequent"] + (" *" if r["filled"] else ""),
            f"{r['support']:.2f}",
        ]
        for _, r in rules.iterrows()
    ]
    col_labels = ["Rule", "Frequency", "Angle of attack", "Velocity", "SPL (output)", "Support"]

    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.axis("off")
    table = ax.table(cellText=cell_text, colLabels=col_labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.25)
    for j in range(len(col_labels)):
        table[0, j].set_facecolor("#d9e2f3")
        table[0, j].set_text_props(fontweight="bold")
    ax.set_title("Mamdani Rule Base (27 rules)", fontweight="bold", pad=10)
    fig.text(0.5, 0.06, "* consequent filled from neighbor rules due to low training support",
             ha="center", fontsize=8)
    plt.savefig(f"{FIG_DIR}/mamdani_rule_table.png", dpi=150, bbox_inches="tight")
    plt.close()


def main():
    fis = MamdaniFIS()
    train = pd.read_csv(TRAIN_PATH)
    medians = {col: float(train[col].median()) for col in fis.inputs}

    plot_output_mfs(fis)
    plot_surface(fis, "Frequency", "Free_stream_velocity", medians, "mamdani_surface_frequency_velocity.png")
    plot_surface(fis, "Frequency", "Angle_of_attack", medians, "mamdani_surface_frequency_angle.png")
    plot_rule_table(fis)

    print("Saved: 4 Mamdani figures in figures/ directory.")


if __name__ == "__main__":
    main()

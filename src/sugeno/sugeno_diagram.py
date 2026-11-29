
import matplotlib.pyplot as plt

from matplotlib.patches import FancyBboxPatch
from pathlib import Path


FIGURES_DIR = Path("figures/sugeno")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(11, 12))

ax.set_xlim(0, 12)
ax.set_ylim(0, 15)
ax.axis("off")


# Draw a system block
def draw_box(x, y, width, height, text, color):

    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.05",
        facecolor=color,
        edgecolor="#334155",
        linewidth=1.3
    )

    ax.add_patch(box)

    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=10
    )


# Draw connection arrow
def arrow(x1, y1, x2, y2):

    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="->",
            color="#475569",
            lw=1.5
        )
    )


# Input variables
draw_box(
    0.5, 13, 3.3, 1,
    "Frequency\n(Hz)",
    "#E2E8F0"
)

draw_box(
    4.35, 13, 3.3, 1,
    "Angle of Attack\n(deg)",
    "#E2E8F0"
)

draw_box(
    8.2, 13, 3.3, 1,
    "Free Stream Velocity\n(m/s)",
    "#E2E8F0"
)

# Input connections
arrow(2.15, 13, 6, 12)
arrow(6, 13, 6, 12)
arrow(9.85, 13, 6, 12)


# Fuzzification
draw_box(
    3, 10.8, 6, 1.2,
    "Fuzzification\n"
    "Triangular MFs: Low, Medium, High",
    "#DBEAFE"
)

arrow(6, 10.8, 6, 10.2)


# Rule evaluation
draw_box(
    3, 9, 6, 1.2,
    "Rule Evaluation\n"
    "27 Rules - Minimum AND Operator",
    "#DBEAFE"
)

arrow(6, 9, 6, 8.4)


# Normalization
draw_box(
    3, 7.2, 6, 1.2,
    "Firing Strength Normalization\n"
    r"$\bar{w}_i = w_i / \sum_j w_j$",
    "#DBEAFE"
)


# Consequent parameters
draw_box(
    0.15, 5.4, 2.4, 1.5,
    "Training Phase\n"
    "Ridge Regularization\n"
    "27 Constants",
    "#FEF3C7"
)


# Consequent evaluation
draw_box(
    3, 5.4, 6, 1.2,
    "Zero-order Consequents\n"
    r"$f_i = c_i$",
    "#DBEAFE"
)

arrow(6, 7.2, 6, 6.6)

arrow(2.55, 6, 3, 6)

arrow(6, 5.4, 6, 4.8)


# Weighted output
draw_box(
    3, 3.6, 6, 1.2,
    "Weighted Output Calculation\n"
    r"$\hat{y} = \sum_i \bar{w}_i c_i$",
    "#DBEAFE"
)

arrow(6, 3.6, 6, 3)


# Final prediction
draw_box(
    3, 1.8, 6, 1.2,
    "Predicted Sound Pressure Level\n(dB)",
    "#CCFBF1"
)


ax.set_title(
    "Zero-order Sugeno Fuzzy Inference System",
    fontsize=16,
    fontweight="bold",
    pad=15
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "sugeno_system_diagram.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Sugeno system diagram saved successfully.")

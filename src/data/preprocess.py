import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

os.makedirs("data/processed", exist_ok=True)
os.makedirs("figures", exist_ok=True)

# data upload and dublicate cleanup

raw_path = "data/raw/airfoil_self_noise.dat"
columns = [
    "Frequency",
    "Angle_of_attack",
    "Chord_length",
    "Free_stream_velocity",
    "Suction_side_displacement_thickness",
    "Sound_pressure_level"
]

df = pd.read_csv(raw_path, sep="\t", names=columns)

print("=== 1. DATASET OVERVIEW ===")
print(f"Initial rows: {df.shape[0]}, Columns: {df.shape[1]}")
print("\nData Types:")
print(df.dtypes)
print("\nMissing Values:")
print(df.isnull().sum())

dup_count = df.duplicated().sum()
print(f"\nDuplicate Rows Found: {dup_count}")
df = df.drop_duplicates().reset_index(drop=True)
print(f"Rows remaining after removing duplicates: {df.shape[0]}")

#train / test devision

RANDOM_SEED = 42
train_full, test_full = train_test_split(
    df, test_size=0.30, random_state=RANDOM_SEED, shuffle=True
)

#outlier value analysis

print("\n=== 2. OUTLIER ANALYSIS (IQR METHOD - TRAINING SET ONLY) ===")
for col in columns:
    Q1 = train_full[col].quantile(0.25)
    Q3 = train_full[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = train_full[(train_full[col] < lower) | (train_full[col] > upper)]
    print(f"{col}: {len(outliers)} outliers (Lower: {lower:.4f}, Upper: {upper:.4f})")

#correlation analysis and eda charts

print("\n=== 3. PEARSON CORRELATION WITH TARGET (TRAINING SET ONLY) ===")
print(train_full.corr(numeric_only=True)["Sound_pressure_level"].sort_values(ascending=False))

#Graph 1: training set variable distributions.

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Training Set (70%) - Feature Distributions", fontsize=14, fontweight="bold")
for i, col in enumerate(columns):
    ax = axes[i // 3][i % 3]
    ax.hist(train_full[col], bins=35, color="steelblue", edgecolor="black", alpha=0.75)
    ax.set_title(col.replace("_", " "))
    ax.set_xlabel("Value")
    ax.set_ylabel("Count")
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figures/01_distributions.png", dpi=150, bbox_inches="tight")
plt.close()

#Graph 2: correlation heat map

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(
    train_full.corr(numeric_only=True),
    annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, linewidths=0.5, ax=ax
)
ax.set_title("Pearson Correlation Matrix (Training Set)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("figures/02_correlation_matrix.png", dpi=150, bbox_inches="tight")
plt.close()

#mandatory 3 input +1 tagget selection and CSV save

selected_inputs = ["Frequency", "Angle_of_attack", "Free_stream_velocity"]
target_col = "Sound_pressure_level"
final_cols = selected_inputs + [target_col]

train_df = train_full[final_cols].copy()
test_df = test_full[final_cols].copy()

train_df.to_csv("data/processed/train.csv", index=False)
test_df.to_csv("data/processed/test.csv", index=False)

print("\n=== 4. TRAINING SET (70%) DESCRIPTIVE STATISTICS (UNIVERSE OF DISCOURSE) ===")
print(f"Train samples: {len(train_df)} | Test samples: {len(test_df)}\n")
stats_table = train_df.describe().T[["min", "25%", "50%", "75%", "max", "mean", "std"]]
print(stats_table.round(4))

#Graph 3: consistency of distribution of Train and Test sets

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("Train (70%) vs Test (30%) Input Distributions", fontsize=13, fontweight="bold")
for i, col in enumerate(selected_inputs):
    ax = axes[i]
    ax.hist(train_df[col], bins=25, alpha=0.6, label="Train (70%)", color="steelblue", edgecolor="black")
    ax.hist(test_df[col], bins=25, alpha=0.6, label="Test (30%)", color="salmon", edgecolor="black")
    ax.set_title(col.replace("_", " "))
    ax.set_xlabel("Value")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figures/03_train_test_split.png", dpi=150, bbox_inches="tight")
plt.close()

#data-driven membership function parameters

mf_config = {
    "random_seed": RANDOM_SEED,
    "inputs": selected_inputs,
    "target": target_col,
    "universe_of_discourse": {},
    "mf_params_triangular": {}
}

for col in final_cols:
    c_min = round(float(train_df[col].min()), 4)
    c_q25 = round(float(train_df[col].quantile(0.25)), 4)
    c_med = round(float(train_df[col].median()), 4)
    c_q75 = round(float(train_df[col].quantile(0.75)), 4)
    c_max = round(float(train_df[col].max()), 4)

    mf_config["universe_of_discourse"][col] = {"min": c_min, "max": c_max}
    mf_config["mf_params_triangular"][col] = {
        "Low": [c_min, c_min, c_q75],
        "Medium": [c_q25, c_med, c_q75],
        "High": [c_q25, c_max, c_max]
    }

with open("data/processed/mf_config.json", "w") as f:
    json.dump(mf_config, f, indent=2)
#Graph 4: visualization of membership functions 
def trimf(x, params):
    a, b, c = params
    y = np.zeros_like(x, dtype=float)
    if a == b == c:
        y[np.isclose(x, a)] = 1.0
        return y
    if b > a:
        idx = (x >= a) & (x <= b)
        y[idx] = (x[idx] - a) / (b - a)
    elif b == a:
        y[np.isclose(x, a)] = 1.0
    if c > b:
        idx = (x >= b) & (x <= c)
        y[idx] = (c - x[idx]) / (c - b)
    elif c == b:
        y[np.isclose(x, c)] = 1.0
    return y

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Data-Driven Triangular Membership Functions (Training Set)", fontsize=14, fontweight="bold")
colors = {"Low": "royalblue", "Medium": "darkorange", "High": "green"}

for idx, col in enumerate(final_cols):
    ax = axes[idx // 2][idx % 2]
    u_min = mf_config["universe_of_discourse"][col]["min"]
    u_max = mf_config["universe_of_discourse"][col]["max"]
    x_vals = np.linspace(u_min, u_max, 500)
    for term, params in mf_config["mf_params_triangular"][col].items():
        y_vals = trimf(x_vals, params)
        ax.plot(x_vals, y_vals, label=f"{term} {params}", color=colors[term], linewidth=2)
        ax.fill_between(x_vals, y_vals, alpha=0.08, color=colors[term])
    ax.set_title(col.replace("_", " "), fontweight="bold")
    ax.set_xlabel("Value")
    ax.set_ylabel("Membership Degree")
    ax.set_ylim(-0.05, 1.1)
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("figures/04_membership_functions.png", dpi=150, bbox_inches="tight")
plt.close()

print("\n✓ Saved: data/processed/train.csv, test.csv, mf_config.json")
print("✓ Saved: 4 figures in figures/ directory.")

import json
import itertools
import numpy as np
import pandas as pd

CONFIG_PATH = "data/processed/mf_config.json"
TRAIN_PATH = "data/processed/train.csv"
OUT_PATH = "src/sugeno/sugeno_rules.csv"

MIN_SUPPORT = 1.0
TERMS = ["Low", "Medium", "High"]
def trimf(x, params):
    a, b, c = params

    x = np.asarray(x, dtype=float)

    left = np.ones_like(x) if b == a else (x - a) / (b - a)

    right = np.ones_like(x) if c == b else (c - x) / (c - b)

    return np.clip(np.minimum(left, right), 0.0, 1.0)
def rule_distance(rule1, rule2):
    term_index = {
        "Low": 0,
        "Medium": 1,
        "High": 2
    }

    return sum(
        abs(term_index[a] - term_index[b])
        for a, b in zip(rule1, rule2)
    )

def main():
    # Load membership function configuration
    with open(CONFIG_PATH) as f:
        cfg = json.load(f)

    inputs = cfg["inputs"]
    target = cfg["target"]
    mfs = cfg["mf_params_triangular"]

    # Load training data
    train = pd.read_csv(TRAIN_PATH)
    y = train[target].to_numpy()
    # Calculate membership degrees
    mu = {
        col: {
            t: trimf(train[col], mfs[col][t])
            for t in TERMS
        }
        for col in inputs
    }
        # Calculate firing strengths and consequents
    rows = []

    for combo in itertools.product(TERMS, repeat=3):

        w = np.minimum.reduce([
            mu[col][t]
            for col, t in zip(inputs, combo)
        ])

        support = w.sum()

        consequent = (
            (w * y).sum() / support
            if support > 0 else np.nan
        )

        rows.append({
            **dict(zip(inputs, combo)),
            "support": support,
            "consequent": consequent
        })

    rules = pd.DataFrame(rows)
        # Identify reliable rules
    reliable_rules = rules[
        rules["support"] >= MIN_SUPPORT
    ].copy()

    # Record original consequent values
    rules["original_consequent"] = rules["consequent"]

    rules["method"] = "weighted_mean"

    # Correct low-support rules
    for idx, row in rules.iterrows():

        if row["support"] >= MIN_SUPPORT:
            continue

        current_rule = tuple(row[col] for col in inputs)

        neighbors = reliable_rules[
            reliable_rules.apply(
                lambda r: rule_distance(
                    current_rule,
                    tuple(r[col] for col in inputs)
                ) == 1,
                axis=1
            )
        ]

        if not neighbors.empty:

            rules.at[idx, "consequent"] = np.average(
                neighbors["consequent"],
                weights=neighbors["support"]
            )

            rules.at[idx, "method"] = "neighbor"

        else:
            rules.at[idx, "consequent"] = y.mean()
            rules.at[idx, "method"] = "global_mean"

    rules.to_csv(OUT_PATH, index=False)

    print(rules.round(3).to_string(index=False))

    print("\nTotal rules:", len(rules))

    print("Low-support rules:",
          (rules["support"] < MIN_SUPPORT).sum())

    print("Corrected rules:",
          (rules["method"] != "weighted_mean").sum())

    print("Missing consequents:",
          rules["consequent"].isna().sum())

    print("\nRules saved to:", OUT_PATH)


if __name__ == "__main__":
    main()
if __name__ == "__main__":
    main()
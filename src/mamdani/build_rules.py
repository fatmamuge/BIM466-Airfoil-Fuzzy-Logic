import json
import itertools
import numpy as np
import pandas as pd

CONFIG_PATH = "data/processed/mf_config.json"
TRAIN_PATH = "data/processed/train.csv"
OUT_PATH = "src/mamdani/rules.csv"
MIN_SUPPORT = 1.0  # rules with lower total firing strength are treated as low-data rules

TERMS = ["Low", "Medium", "High"]
OUTPUT_MF_PATH = "src/mamdani/output_mfs.json"


def trimf(x, params):
    # triangular membership function (also works as a shoulder when a == b or b == c)
    a, b, c = params
    x = np.asarray(x, dtype=float)
    left = np.ones_like(x) if b == a else (x - a) / (b - a)
    right = np.ones_like(x) if c == b else (c - x) / (c - b)
    return np.clip(np.minimum(left, right), 0.0, 1.0)

OUT_TERMS = ["VeryLow", "Low", "SlightlyLow", "Medium", "SlightlyHigh", "High", "VeryHigh"]

def build_output_mfs(y):
    # seven symmetric triangular output sets, equally spaced over the training target range
    p = np.round(np.linspace(y.min(), y.max(), len(OUT_TERMS)), 4).tolist()
    mfs = {}
    for i, t in enumerate(OUT_TERMS):
        a = p[max(i - 1, 0)]
        c = p[min(i + 1, len(p) - 1)]
        mfs[t] = [a, p[i], c]
    return mfs

def main():
    # load config and training data
    with open(CONFIG_PATH) as f:
        cfg = json.load(f)
    inputs = cfg["inputs"]
    target = cfg["target"]
    mfs = cfg["mf_params_triangular"]

    train = pd.read_csv(TRAIN_PATH)
    y = train[target].to_numpy()

    # membership degrees of training samples for each input and term
    mu = {col: {t: trimf(train[col], mfs[col][t]) for t in TERMS} for col in inputs}

    # firing strength (AND = min) and weighted mean target for all 27 rules
    rows = []
    for combo in itertools.product(TERMS, repeat=3):
        w = np.minimum.reduce([mu[col][t] for col, t in zip(inputs, combo)])
        support = w.sum()
        y_mean = (w * y).sum() / support if support > 0 else np.nan
        rows.append({**dict(zip(inputs, combo)), "support": support, "y_mean": y_mean})
    rules = pd.DataFrame(rows)

    # fill low-data rules using neighbor rules (one term difference)
    idx = rules[inputs].apply(lambda s: s.map(TERMS.index)).to_numpy()
    strong = rules["support"] >= MIN_SUPPORT
    rules["filled"] = False
    for i in np.where(~strong)[0]:
        dist = np.abs(idx - idx[i]).sum(axis=1)
        nb = strong & (dist == 1)
        if nb.any():
            w = rules.loc[nb, "support"]
            rules.loc[i, "y_mean"] = (w * rules.loc[nb, "y_mean"]).sum() / w.sum()
            rules.loc[i, "filled"] = True
    rules["y_mean"] = rules["y_mean"].fillna(y.mean())

    # output sets from training target range
    out_mfs = build_output_mfs(y)
    with open(OUTPUT_MF_PATH, "w") as f:
        json.dump(out_mfs, f, indent=2)
    print("Output MFs:", out_mfs, "\n")

    # rule consequent: output set with the highest membership for y_mean
    rules["consequent"] = [
        max(out_mfs, key=lambda t: trimf([v], out_mfs[t])[0]) for v in rules["y_mean"]
    ]

    # save and print the rule base
    rules.insert(0, "rule", range(1, len(rules) + 1))
    rules.round(3).to_csv(OUT_PATH, index=False)
    print(rules.round(2).to_string(index=False))
    print(f"\nFilled rules (support < {MIN_SUPPORT}): {int(rules['filled'].sum())}")


if __name__ == "__main__":
    main()
import os
import sys
import json
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_rules import trimf, CONFIG_PATH, TRAIN_PATH, OUTPUT_MF_PATH, OUT_PATH as RULES_PATH

N_POINTS = 1001   # resolution of the output universe for centroid
BATCH_SIZE = 200  # samples processed at once to limit memory use


class MamdaniFIS:
    def __init__(self):
        # load input sets, output sets and rule base
        with open(CONFIG_PATH) as f:
            cfg = json.load(f)
        self.inputs = cfg["inputs"]
        self.target = cfg["target"]
        self.in_mfs = {col: cfg["mf_params_triangular"][col] for col in self.inputs}
        self.ranges = {col: cfg["universe_of_discourse"][col] for col in self.inputs}
        with open(OUTPUT_MF_PATH) as f:
            self.out_mfs = json.load(f)
        self.rules = pd.read_csv(RULES_PATH)

        # output universe and output set of each rule (27 x N_POINTS)
        y_range = cfg["universe_of_discourse"][self.target]
        self.y_grid = np.linspace(y_range["min"], y_range["max"], N_POINTS)
        self.rule_curves = np.array(
            [trimf(self.y_grid, self.out_mfs[c]) for c in self.rules["consequent"]]
        )

    def firing_strengths(self, X):
        # rule firing strengths with AND = min (n_samples x 27)
        mu = {}
        for col in self.inputs:
            x = np.clip(X[col].to_numpy(dtype=float), self.ranges[col]["min"], self.ranges[col]["max"])
            mu[col] = {t: trimf(x, p) for t, p in self.in_mfs[col].items()}
        w = np.ones((len(X), len(self.rules)))
        for j, rule in self.rules.iterrows():
            for col in self.inputs:
                w[:, j] = np.minimum(w[:, j], mu[col][rule[col]])
        return w

    def predict(self, X):
        w = self.firing_strengths(X)
        y_pred = np.empty(len(X))
        for s in range(0, len(X), BATCH_SIZE):
            wb = w[s:s + BATCH_SIZE]
            # implication = min, aggregation = max
            agg = np.minimum(wb[:, :, None], self.rule_curves[None, :, :]).max(axis=1)
            # centroid defuzzification
            area = agg.sum(axis=1)
            y_pred[s:s + BATCH_SIZE] = (agg * self.y_grid).sum(axis=1) / np.where(area > 0, area, 1)
        return y_pred


def main():
    # sanity check on training data only (test data is used by the common evaluation script)
    fis = MamdaniFIS()
    train = pd.read_csv(TRAIN_PATH)
    X, y = train[fis.inputs], train[fis.target].to_numpy()

    start = time.perf_counter()
    y_pred = fis.predict(X)
    elapsed = time.perf_counter() - start

    mae = np.mean(np.abs(y - y_pred))
    rmse = np.sqrt(np.mean((y - y_pred) ** 2))
    r2 = 1 - np.sum((y - y_pred) ** 2) / np.sum((y - y.mean()) ** 2)

    print(f"Train samples: {len(y)}")
    print(f"MAE:  {mae:.3f}")
    print(f"RMSE: {rmse:.3f}")
    print(f"R2:   {r2:.3f}")
    print(f"Prediction range: {y_pred.min():.2f} - {y_pred.max():.2f}")
    print(f"Average time per sample: {elapsed / len(y) * 1000:.4f} ms")


if __name__ == "__main__":
    main()
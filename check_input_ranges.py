import json
import pandas as pd

CONFIG_PATH = "data/processed/mf_config.json"
TEST_PATH = "data/processed/test.csv"

with open(CONFIG_PATH) as f:
    cfg = json.load(f)

test = pd.read_csv(TEST_PATH)

ranges = cfg["universe_of_discourse"]

print("--- Input Range Check ---")

for col in cfg["inputs"]:

    train_min = ranges[col]["min"]
    train_max = ranges[col]["max"]

    below = (test[col] < train_min).sum()
    above = (test[col] > train_max).sum()

    print(f"\nInput: {col}")
    print(f"Training range: {train_min} - {train_max}")
    print(f"Test range: {test[col].min()} - {test[col].max()}")
    print(f"Below training minimum: {below}")
    print(f"Above training maximum: {above}")
    print(f"Total out-of-range values: {below + above}")
    
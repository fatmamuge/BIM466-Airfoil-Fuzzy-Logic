
from first_order_model import *


def main():

    cfg = config()

    data = pd.read_csv(DATA / "train.csv")

    X = data[cfg["inputs"]]
    y = data[cfg["target"]].to_numpy()

    # Train final model
    model = fit(
        X,
        y,
        cfg["mf_params_triangular"]
    )

    OUT.mkdir(exist_ok=True)

    # Save model parameters
    (OUT / "first_order_parameters.json").write_text(
        json.dumps(model, indent=2)
    )

    # Build rule table
    rules = pd.DataFrame(
        [
            [TERMS[k] for k in combo]
            for combo in COMBOS
        ],
        columns=cfg["inputs"]
    )

    rules[["p", "q", "r", "s"]] = np.array(
        model["coefficients"]
    )

    rules["support"] = model["supports"]

    rules["method"] = np.where(
        rules["support"] >= MIN_SUPPORT,
        "ridge",
        "neighbor_or_global"
    )

    rules.to_csv(
        OUT / "first_order_rules.csv",
        index=False
    )

    # Training performance
    predictions = predict(X, model)

    results = metrics(y, predictions)

    print("\n--- First-order Training ---")

    for name, value in results.items():

        print(f"{name}: {value:.4f}")

    print("\nTotal rules:", len(rules))

    print(
        "Missing coefficients:",
        rules[["p", "q", "r", "s"]]
        .isna()
        .sum()
        .sum()
    )

    print("Saved:", OUT)


if __name__ == "__main__":
    main()

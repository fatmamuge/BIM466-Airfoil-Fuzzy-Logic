
from first_order_model import *
from sklearn.model_selection import KFold


def main():

    cfg = config()

    data = pd.read_csv(DATA / "train.csv")

    X = data[cfg["inputs"]]
    y = data[cfg["target"]].to_numpy()

    rows = []

    kfold = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    for fold, (tr, va) in enumerate(
        kfold.split(X), start=1
    ):

        # Train using fold-specific data
        model = fit(
            X.iloc[tr],
            y[tr],
            fold_mfs(X.iloc[tr])
        )

        # Training performance
        a = metrics(
            y[tr],
            predict(X.iloc[tr], model)
        )

        # Validation performance
        b = metrics(
            y[va],
            predict(X.iloc[va], model)
        )

        row = {
            "Fold": fold,

            **{
                "Train_" + k: v
                for k, v in a.items()
            },

            **{
                "Val_" + k: v
                for k, v in b.items()
            },

            "R2_Gap": a["R2"] - b["R2"]
        }

        rows.append(row)

    df = pd.DataFrame(rows)

    print("\n--- Fold Results ---")
    print(df.round(4).to_string(index=False))

    # Calculate mean and standard deviation
    summary = (
        df.drop(columns="Fold")
        .mean()
        .to_dict()
    )

    summary["Val_R2_STD"] = df.Val_R2.std()

    summary["Val_RMSE_STD"] = (
        df.Val_RMSE.std()
    )

    print("\n--- First-order CV ---")

    print(
        pd.Series(summary)
        .round(4)
        .to_string()
    )

    # Save results
    OUT.mkdir(exist_ok=True)

    df.to_csv(
        OUT / "first_order_cv_folds.csv",
        index=False
    )

    pd.DataFrame([summary]).to_csv(
        OUT / "first_order_cv_summary.csv",
        index=False
    )


if __name__ == "__main__":
    main()

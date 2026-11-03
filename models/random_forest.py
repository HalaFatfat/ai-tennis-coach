
# A7 - Random Forest

import json
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from config import CHECKPOINTS


def main():
    data = pd.read_csv("data/features.csv")

    with open("data/splits.json") as f:
        splits = json.load(f)

    exclude = ["video", "participant_id", "stroke_type", "skill_level"]
    features = [c for c in data.columns if c not in exclude]

    train = data[data["participant_id"].isin(splits["train"])]
    val = data[data["participant_id"].isin(splits["val"])]
    test = data[data["participant_id"].isin(splits["test"])]

    assert len(train) + len(val) + len(test) == len(data)
    assert len(features) == 59

    configs = [
        {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1},
        {"n_estimators": 300, "max_depth": 15, "min_samples_leaf": 2},
        {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 4},
    ]

    best_score = -1
    best_config = None

    print("Train:", len(train), "Val:", len(val), "Test:", len(test))

    for config in configs:
        model = RandomForestClassifier(
            **config, random_state=42, n_jobs=-1
        )
        model.fit(train[features], train["stroke_type"])

        score = f1_score(
            val["stroke_type"],
            model.predict(val[features]),
            average="macro",
            zero_division=0
        )

        print(config, "Validation Macro-F1:", round(score, 4))

        if score > best_score:
            best_score = score
            best_config = config

    combined = pd.concat([train, val])

    model = RandomForestClassifier(
        **best_config, random_state=42, n_jobs=-1
    )
    model.fit(combined[features], combined["stroke_type"])

    predictions = model.predict(test[features])
    labels = sorted(data["stroke_type"].unique())

    print("\nBest configuration:", best_config)
    print("Validation Macro-F1:", round(best_score, 4))
    print("Test Accuracy:", round(
        accuracy_score(test["stroke_type"], predictions), 4
    ))
    print("Test Macro-F1:", round(
        f1_score(
            test["stroke_type"], predictions,
            average="macro", zero_division=0
        ), 4
    ))
    print("\n", classification_report(
        test["stroke_type"], predictions,
        labels=labels, zero_division=0
    ))

    Path(CHECKPOINTS).mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    joblib.dump(
        {"model": model, "feature_columns": features},
        Path(CHECKPOINTS) / "random_forest.joblib"
    )

    # Confusion matrix
    cm = confusion_matrix(
        test["stroke_type"], predictions, labels=labels
    )

    # Save CSV
    pd.DataFrame(
        cm, index=labels, columns=labels
    ).to_csv("results/rf_confusion_matrix.csv")

    # Save PNG for presentation
    fig, ax = plt.subplots(figsize=(12, 10))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels
    )
    display.plot(
        ax=ax,
        xticks_rotation=45,
        colorbar=False,
        cmap="Blues"
    )

    ax.set_title("Random Forest - Confusion Matrix")
    plt.tight_layout()

    fig.savefig(
        "results/rf_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

    print("\nModel and confusion matrix saved.")
    print("CSV: results/rf_confusion_matrix.csv")
    print("PNG: results/rf_confusion_matrix.png")


if __name__ == "__main__":
    main()

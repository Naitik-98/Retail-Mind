from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, ConfusionMatrixDisplay
)
from data_utils import prepare_data, OUTPUT_DIR, build_model_result


def run():
    print("\n========== GAUSSIAN NAIVE BAYES CLASSIFIER ==========")
    print("Purpose: classify each transaction as Purchase or Return.")
    X_train, X_test, y_train, y_test = prepare_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Input features: {', '.join(X_train.columns)}")
    print(f"Evaluation: {len(X_test)} held-out transactions.")
    print("Precision, recall, and F1 use weighted Purchase/Return averages.")

    # Scaling is fitted only on training data to avoid data leakage.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = GaussianNB()
    model.fit(X_train_scaled, y_train)
    predictions = model.predict(X_test_scaled)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, average="weighted", zero_division=0),
        "recall": recall_score(y_test, predictions, average="weighted", zero_division=0),
        "f1_score": f1_score(y_test, predictions, average="weighted", zero_division=0)
    }

    print("Selected model: Gaussian Naive Bayes with standardized input features")
    print("Scores (percent):")
    for metric_name, score in metrics.items():
        print(f"  {metric_name.replace('_', ' ').title()}: {score * 100:.2f}%")
    print("\nPer-class results (precision, recall, F1-score, and sample count):")
    print(classification_report(y_test, predictions, zero_division=0))

    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, labels=["Purchase", "Return"], cmap="Blues"
    )
    plt.title("Naive Bayes Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "naive_bayes_confusion_matrix.png", dpi=200)
    plt.close()

    names = ["Accuracy", "Precision", "Recall", "F1 Score"]
    values = [
        metrics["accuracy"] * 100,
        metrics["precision"] * 100,
        metrics["recall"] * 100,
        metrics["f1_score"] * 100
    ]
    plt.figure(figsize=(8, 5))
    bars = plt.bar(names, values)
    plt.ylabel("Score (%)")
    plt.ylim(0, 100)
    plt.title("Gaussian Naive Bayes: Purchase/Return Classification Metrics")
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, value + 1,
                 f"{value:.2f}%", ha="center")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "naive_bayes_performance.png", dpi=200)
    plt.close()

    with open(OUTPUT_DIR / "naive_bayes_report.txt", "w", encoding="utf-8") as f:
        f.write("GAUSSIAN NAIVE BAYES CLASSIFIER MODEL REPORT\n")
        f.write("Task: classify each transaction as Purchase or Return.\n")
        f.write(f"Features: {', '.join(X_train.columns)}\n")
        f.write("Selected model: Gaussian Naive Bayes with standardized features.\n")
        f.write(f"Training samples: {len(X_train)}; test samples: {len(X_test)}.\n")
        f.write("Precision, recall, and F1 are weighted averages across Purchase and Return.\n\n")
        for metric_name, score in metrics.items():
            f.write(f"{metric_name.replace('_', ' ').title()}: {score * 100:.2f}%\n")
        f.write("\nPer-class precision, recall, F1-score, and sample count:\n")
        f.write(classification_report(y_test, predictions, zero_division=0))

    return build_model_result(
        "Gaussian Naive Bayes", metrics, X_train, X_test
    )


if __name__ == "__main__":
    run()

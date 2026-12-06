from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, ConfusionMatrixDisplay
)
from data_utils import prepare_data, OUTPUT_DIR

def run():
    print("\n========== GAUSSIAN NAIVE BAYES ==========")
    X_train, X_test, y_train, y_test = prepare_data()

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

    print(f"Naive Bayes Accuracy: {metrics['accuracy'] * 100:.2f}%")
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
    plt.title("Gaussian Naive Bayes Performance")
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, value + 1,
                 f"{value:.2f}%", ha="center")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "naive_bayes_performance.png", dpi=200)
    plt.close()

    with open(OUTPUT_DIR / "naive_bayes_report.txt", "w", encoding="utf-8") as f:
        f.write("Gaussian Naive Bayes\n")
        f.write(f"Accuracy: {metrics['accuracy'] * 100:.2f}%\n")
        f.write(classification_report(y_test, predictions, zero_division=0))

    return {"model": "Gaussian Naive Bayes", **metrics}

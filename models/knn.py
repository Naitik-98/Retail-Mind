from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, ConfusionMatrixDisplay
)
from data_utils import prepare_data, OUTPUT_DIR, build_model_result


def run():
    print("\n========== K-NEAREST NEIGHBORS (KNN) ==========")
    print("Purpose: classify each transaction as Purchase or Return.")
    X_train, X_test, y_train, y_test = prepare_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Input features: {', '.join(X_train.columns)}")
    print(f"Evaluation: {len(X_test)} held-out transactions.")
    print("Precision, recall, and F1 use weighted Purchase/Return averages.")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = KNeighborsClassifier(
        n_neighbors=5, metric="euclidean",
        weights="distance", n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)
    predictions = model.predict(X_test_scaled)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, average="weighted", zero_division=0),
        "recall": recall_score(y_test, predictions, average="weighted", zero_division=0),
        "f1_score": f1_score(y_test, predictions, average="weighted", zero_division=0)
    }

    print("Selected model: KNN (k=5, Euclidean distance, distance-weighted voting)")
    print("Scores (percent):")
    for metric_name, score in metrics.items():
        print(f"  {metric_name.replace('_', ' ').title()}: {score * 100:.2f}%")
    print("\nPer-class results (precision, recall, F1-score, and sample count):")
    print(classification_report(y_test, predictions, zero_division=0))

    # Compare neighbor counts using the same held-out test set.
    k_values = [3, 5, 7, 9]
    k_accuracies = []
    for k in k_values:
        candidate = KNeighborsClassifier(
            n_neighbors=k, metric="euclidean",
            weights="distance", n_jobs=-1
        )
        candidate.fit(X_train_scaled, y_train)
        k_accuracies.append(accuracy_score(y_test, candidate.predict(X_test_scaled)))

    plt.figure(figsize=(8, 5))
    plt.plot(k_values, k_accuracies, marker="o")
    plt.xlabel("Number of Neighbors (k)")
    plt.ylabel("Accuracy (%)")
    plt.title("KNN Accuracy by Number of Neighbors")
    plt.xticks(k_values)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "knn_accuracy_comparison.png", dpi=200)
    plt.close()

    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, labels=["Purchase", "Return"], cmap="Blues"
    )
    plt.title("KNN Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "knn_confusion_matrix.png", dpi=200)
    plt.close()

    with open(OUTPUT_DIR / "knn_report.txt", "w", encoding="utf-8") as f:
        f.write("K-NEAREST NEIGHBORS (KNN) MODEL REPORT\n")
        f.write("Task: classify each transaction as Purchase or Return.\n")
        f.write(f"Features: {', '.join(X_train.columns)}\n")
        f.write("Selected model: k=5, Euclidean distance, distance-weighted voting.\n")
        f.write(f"Training samples: {len(X_train)}; test samples: {len(X_test)}.\n")
        f.write("Precision, recall, and F1 are weighted averages across Purchase and Return.\n\n")
        for metric_name, score in metrics.items():
            f.write(f"{metric_name.replace('_', ' ').title()}: {score * 100:.2f}%\n")
        f.write("\nPer-class precision, recall, F1-score, and sample count:\n")
        f.write(classification_report(y_test, predictions, zero_division=0))
        f.write("\nK-value comparison: accuracy on the same held-out test set\n")
        for k, score in zip(k_values, k_accuracies):
            f.write(f"k={k}: {score * 100:.2f}%\n")

    return build_model_result("KNN (k=5)", metrics, X_train, X_test)


if __name__ == "__main__":
    run()

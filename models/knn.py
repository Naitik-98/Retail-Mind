from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)
from data_utils import prepare_data, OUTPUT_DIR

def run():
    print("\n========== KNN ==========")
    X_train, X_test, y_train, y_test = prepare_data()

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

    print(f"KNN Accuracy: {metrics['accuracy'] * 100:.2f}%")
    print(classification_report(y_test, predictions, zero_division=0))

    # K-value comparison, matching the team's KNN experiment.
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
    plt.xlabel("K Values")
    plt.ylabel("Accuracy")
    plt.title("KNN Accuracy Comparison")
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
        f.write("KNN (k=5)\n")
        f.write(f"Accuracy: {metrics['accuracy'] * 100:.2f}%\n")
        f.write(classification_report(y_test, predictions, zero_division=0))
        f.write("\nK-value accuracy:\n")
        for k, score in zip(k_values, k_accuracies):
            f.write(f"K={k}: {score * 100:.2f}%\n")

    return {"model": "KNN (k=5)", **metrics}

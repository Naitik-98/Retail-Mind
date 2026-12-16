from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, ConfusionMatrixDisplay
)
from data_utils import prepare_data, OUTPUT_DIR, build_model_result


def run():
    print("\n========== DECISION TREE CLASSIFIER ==========")
    print("Purpose: classify each transaction as Purchase or Return.")
    X_train, X_test, y_train, y_test = prepare_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Input features: {', '.join(X_train.columns)}")
    print(f"Evaluation: {len(X_test)} held-out transactions.")
    print("Precision, recall, and F1 use weighted Purchase/Return averages.")

    # Decision trees do not require feature scaling.
    # Compare the selected maximum depth with alternatives below.
    model = DecisionTreeClassifier(
        max_depth=15, random_state=42
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, average="weighted", zero_division=0),
        "recall": recall_score(y_test, predictions, average="weighted", zero_division=0),
        "f1_score": f1_score(y_test, predictions, average="weighted", zero_division=0)
    }

    print("Selected model: Decision Tree (maximum depth=15)")
    print("Scores (percent):")
    for metric_name, score in metrics.items():
        print(f"  {metric_name.replace('_', ' ').title()}: {score * 100:.2f}%")
    print("\nPer-class results (precision, recall, F1-score, and sample count):")
    print(classification_report(y_test, predictions, zero_division=0))

    depths = [3, 5, 7, 10, 15, 20, None]
    depth_scores = []
    for depth in depths:
        candidate = DecisionTreeClassifier(max_depth=depth, random_state=42)
        candidate.fit(X_train, y_train)
        depth_scores.append(accuracy_score(y_test, candidate.predict(X_test)))

    depth_labels = ["None" if d is None else str(d) for d in depths]
    plt.figure(figsize=(8, 5))
    plt.plot(depth_labels, depth_scores, marker="o")
    plt.xlabel("Maximum Tree Depth")
    plt.ylabel("Accuracy (%)")
    plt.title("Decision Tree Accuracy by Maximum Depth")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "decision_tree_accuracy_comparison.png", dpi=200)
    plt.close()

    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, labels=["Purchase", "Return"], cmap="Blues"
    )
    plt.title("Decision Tree Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "decision_tree_confusion_matrix.png", dpi=200)
    plt.close()

    # Save a readable tree visualization, limited to the first few levels.
    plt.figure(figsize=(18, 10))
    plot_tree(
        model,
        feature_names=list(X_train.columns),
        class_names=["Purchase", "Return"],
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=8
    )
    plt.title("Decision Tree Visualization (first 3 levels)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "decision_tree_visualization.png", dpi=200)
    plt.close()

    with open(OUTPUT_DIR / "decision_tree_report.txt", "w", encoding="utf-8") as f:
        f.write("DECISION TREE CLASSIFIER MODEL REPORT\n")
        f.write("Task: classify each transaction as Purchase or Return.\n")
        f.write(f"Features: {', '.join(X_train.columns)}\n")
        f.write("Selected model: maximum depth=15.\n")
        f.write(f"Training samples: {len(X_train)}; test samples: {len(X_test)}.\n")
        f.write("Precision, recall, and F1 are weighted averages across Purchase and Return.\n\n")
        for metric_name, score in metrics.items():
            f.write(f"{metric_name.replace('_', ' ').title()}: {score * 100:.2f}%\n")
        f.write("\nPer-class precision, recall, F1-score, and sample count:\n")
        f.write(classification_report(y_test, predictions, zero_division=0))
        f.write("\nDepth comparison: accuracy on the same held-out test set\n")
        for depth, score in zip(depth_labels, depth_scores):
            f.write(f"maximum depth={depth}: {score * 100:.2f}%\n")

    return build_model_result(
        "Decision Tree (depth=15)", metrics, X_train, X_test
    )


if __name__ == "__main__":
    run()

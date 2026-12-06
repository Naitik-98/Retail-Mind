from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, ConfusionMatrixDisplay
)
from data_utils import prepare_data, OUTPUT_DIR

def run():
    print("\n========== DECISION TREE ==========")
    X_train, X_test, y_train, y_test = prepare_data()

    # Decision trees do not require feature scaling.
    # max_depth=15 is included among the depths shown in the team's uploaded graph.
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

    print(f"Decision Tree Accuracy: {metrics['accuracy'] * 100:.2f}%")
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
    plt.ylabel("Accuracy")
    plt.title("Decision Tree Accuracy Comparison")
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
        f.write("Decision Tree (max_depth=15)\n")
        f.write(f"Accuracy: {metrics['accuracy'] * 100:.2f}%\n")
        f.write(classification_report(y_test, predictions, zero_division=0))
        f.write("\nDepth comparison:\n")
        for depth, score in zip(depth_labels, depth_scores):
            f.write(f"max_depth={depth}: {score * 100:.2f}%\n")

    return {"model": "Decision Tree (depth=15)", **metrics}

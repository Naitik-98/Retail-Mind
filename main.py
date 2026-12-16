import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_utils import OUTPUT_DIR
from models.knn import run as run_knn
from models.decision_tree import run as run_decision_tree
from models.naive_bayes import run as run_naive_bayes

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Each model uses the same data preparation, balance, and train/test split.
    results = [
        run_knn(),
        run_decision_tree(),
        run_naive_bayes()
    ]

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    with open(OUTPUT_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    # Final comparison chart: actual scores calculated by these scripts.
    plt.figure(figsize=(9, 5))
    bars = plt.bar(
        results_df["model"],
        results_df["accuracy"] * 100
    )
    plt.title("RetailMind - Model Accuracy Comparison")
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 100)
    plt.xticks(rotation=15, ha="right")
    for bar, value in zip(bars, results_df["accuracy"] * 100):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1,
            f"{value:.2f}%",
            ha="center"
        )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "final_model_comparison.png", dpi=200)
    plt.close()

    print("\n========== FINAL MODEL COMPARISON ==========")
    print("Task: classify each transaction as Purchase or Return.")
    print("Scores are fractions from 0 to 1; precision, recall, and F1 use weighted class averages.")
    print(results_df[["model", "accuracy", "precision", "recall", "f1_score"]].to_string(index=False))
    print("\nMetric meanings: accuracy = correct predictions; precision = correctness of predicted classes;")
    print("recall = correctly found actual classes; F1 = harmonic mean of precision and recall.")
    print("\nAll model runs completed.")
    print(f"Results and graphs saved in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()

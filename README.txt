RETAILMIND - DATA MINING PROJECT

Setup
=====

1. Place all source datasets in `data/Orginal Data`. Supported formats are
   CSV, XLSX, and XLS. Every supported file is merged, and every sheet in each
   Excel workbook is included.
2. Install dependencies with `py -m pip install -r requirements.txt`.
3. Run `py data_cleaning.py` to merge and clean the source data before running
   any model. Duplicate rows across files are removed during cleaning.

The merged, cleaned dataset is saved as one file at
`data/cleaned_data/cleaned_data.csv`. It is overwritten each time cleaning
runs, and all models read this cleaned file rather than the original sources.
Cleaning displays a per-column summary and saves it to
`outputs/column_statistics.csv` and `outputs/cleaning_report.txt`. Numeric
columns show minimum, maximum, and average. Date columns show earliest, latest,
and average date. Text columns show the least/most frequent values; an average
is not defined for text.

Run models individually
=======================

Run these commands from the project root after cleaning the dataset:

- `py models/knn.py` — K-nearest neighbors; compares k values 3, 5, 7, and 9.
- `py models/decision_tree.py` — Decision Tree; compares maximum tree depths.
- `py models/naive_bayes.py` — Gaussian Naive Bayes.

Each script also works when run from inside the `models` folder, for example
`py knn.py`. Each model saves a report and relevant graphs in `outputs`.

Run all models and compare them
===============================

Run `py main.py` to execute all three models using the same balanced data and
stratified 80/20 train/test split. The models classify each transaction as
`Purchase` or `Return`, using these input features: `AbsQuantity`, `Price`,
`AbsTotalAmount`, `Month`, `DayOfWeek`, and `Hour`.

The reports include accuracy, precision, recall, and F1-score as percentages.
Precision, recall, and F1-score are weighted averages across the two classes.
Accuracy is the share of all test predictions that are correct. Precision
measures correctness among predictions of a class; recall measures how many
actual examples of a class were found; F1-score is the harmonic mean of
precision and recall. Per-class scores and sample counts are also shown.

Output files
============

- `outputs/knn_report.txt` and `outputs/knn_accuracy_comparison.png`
- `outputs/decision_tree_report.txt` and the decision-tree comparison/visualization files
- `outputs/naive_bayes_report.txt` and `outputs/naive_bayes_performance.png`
- `outputs/model_comparison.csv` and `outputs/model_comparison.json` — model names,
  experiment details, and scores; metric values are fractions from 0 to 1.
- `outputs/final_model_comparison.png` — accuracy comparison across models.


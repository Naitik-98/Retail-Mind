# Retail-Mind: Historical Purchase-versus-Return Classification

**Course:** Data Warehousing and Data Mining · **Semester:** Fall 2026–27  
**Student:** [Add name and ID]

## Dataset

The project uses the public **Online Retail II** dataset from the UCI Machine Learning Repository ([dataset page](https://archive.ics.uci.edu/dataset/502/online+retail+ii)), supplied as `online_retail_II.xlsx`. The workbook contains two sheets: 525,461 rows for 2009–2010 and 541,910 rows for 2010–2011, or **1,067,371 transaction rows** and eight source attributes: Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, and Country.

The question is: **How well can transaction-line quantity, unit price, time, and country distinguish recorded return lines from purchase lines?** A line is labeled `Return` when Quantity is negative and `Purchase` otherwise. This dataset was selected because it is public, large, spans two years, and contains historical purchase and return records suitable for this retrospective classification task. It does **not** support claims about predicting future returns.

## Analysis

The cleaned workbook contains one `Cleaned Data` sheet with 1,027,017 rows and 14 columns (the eight source attributes, source-sheet tracking, and five derived fields). The date range is 2009-12-01 through 2011-12-09.

| Cleaned-data measure | Result |
|---|---:|
| Purchase lines | 1,007,914 (98.14%) |
| Return lines | 19,103 (1.86%) |
| Missing Customer ID | 229,202 (22.32%) |
| Duplicate rows remaining | 0 |
| Rows with nonpositive Price remaining | 0 |

**Comment:** Returns are a small minority. Accuracy alone can therefore hide poor return detection; precision, recall, F1, and precision-recall AUC are important alongside accuracy and ROC-AUC. Customer ID is not a model feature, so its missing values were retained rather than imputed.

## Preprocessing

| Cleaning action | Rows / values |
|---|---:|
| Original source rows | 1,067,371 |
| Exact duplicates removed (ignoring SourceSheet) | 34,335 |
| Missing/invalid required-field rows removed | 0 |
| Invalid Quantity, Price, or InvoiceDate conversions | 0 |
| Negative-price rows removed | 5 |
| Zero-price no-charge rows removed | 6,014 |
| Rows retained in `Cleaned Data` | 1,027,017 |
| Missing / blank Country values filled as `Unknown` | 0 / 0 |
| Negative-quantity return lines retained | 19,103 |
| Rows with absolute Quantity > 100 retained | 10,556 |

**Comment:** The row arithmetic reconciles: 1,067,371 − 34,335 − 5 − 6,014 = 1,027,017. The script writes the cleaned rows to `cleaned_retail_data.xlsx` → `Cleaned Data`, reloads that sheet, and uses the reloaded data for the quality profile, charts, feature creation, splits, validation, and final evaluation. Zero-price lines were excluded as no-charge transactions; they may include legitimate free samples, so this choice is a limitation. Large quantities were retained as potentially genuine bulk orders; clipping at ±100 is only for histogram display.

## Algorithm

The target is derived from Quantity’s sign. Numeric model features are absolute Quantity, Price, Month, DayOfWeek, and Hour; Country is one-hot encoded. Numeric values are median-imputed and standardized in the model pipeline. Invoice is used only to keep invoice groups separated across data partitions; Customer ID, StockCode, Description, and raw Quantity are not model inputs.

K-Nearest Neighbors (KNN) was selected to test local patterns in the scaled numeric and encoded categorical features. Gaussian Naive Bayes was included as a probabilistic comparison. The tested KNN values were *k* = 3, 5, 7, and 9 with distance weights; Naive Bayes tested variance smoothing values 10⁻⁹ through 10⁻⁶. For each model family, settings were selected by Return F1 on validation data, then evaluated on a separate test partition.

A stratified invoice-group split generator used five folds, with its first split used as the single outer holdout (821,613 training rows across 38,695 invoices; 205,404 test rows across 9,674 invoices). A 20% group-based validation split was taken from training. Training was balanced to 20,000 rows; validation and test were capped at 10,000 rows each and were not balanced. This design limits invoice leakage and preserves the naturally low return prevalence in evaluation samples.

## Results and Findings

| Pipeline / selected model | Accuracy | Balanced accuracy | Return precision | Return recall | Return F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline `result.html`: KNN (*k*=5) | 0.6687 | 0.6176 | 0.0341 | 0.5644 | 0.0644 | 0.6504 | 0.0367 |
| Baseline: Gaussian Naive Bayes (10⁻⁸) | 0.0375 | 0.5040 | 0.0204 | 0.9901 | 0.0399 | 0.6170 | 0.0340 |
| Cleaned `clnresult.html`: KNN (*k*=7) | 0.6523 | 0.6369 | 0.0321 | 0.6209 | 0.0610 | 0.6706 | 0.0392 |
| Cleaned: Gaussian Naive Bayes (10⁻⁹) | 0.0301 | 0.4845 | 0.0176 | 0.9560 | 0.0346 | 0.5844 | 0.0290 |

**Comment:** The cleaned KNN had the highest cleaned-pipeline test F1. Its test confusion matrix was:

|  | Predicted Purchase | Predicted Return |
|---|---:|---:|
| Actual Purchase | 6,410 | 3,408 |
| Actual Return | 69 | 113 |

It found 113 of 182 returns (62.1% recall), but only 113 of 3,521 predicted returns were correct (3.2% precision). Its PR-AUC (0.0392) is above the 1.82% test prevalence baseline, but the false-positive burden is high. It is suitable for exploratory analysis, not operational decisions without further feature work and threshold evaluation on separate data.

The cleaned pipeline’s ROC-AUC and PR-AUC were higher than the baseline KNN’s, while its precision and F1 were slightly lower. The comparison is not a controlled experiment: the cleaned pipeline removed 6,014 zero-price rows, changing the evaluated population and test partition. Both reports are retrospective transaction-line classification, not future-return prediction. Other limitations include the historical two-year period and use of one outer holdout rather than repeated cross-validation or a temporal future-period test.

**Academic integrity:** This report was drafted with AI assistance from the generated project artifacts. Verify the figures, revise the explanations in your own words, and disclose assistance according to the course policy before submission.
"""Retail transaction Purchase/Return analysis.

Run this file in Visual Studio or from a terminal. A file picker asks for the
original UCI Online Retail II XLSX. Results and embedded charts are written to
clnresult.html in this script's folder. Required packages: pandas, numpy,
scikit-learn, matplotlib, seaborn, and openpyxl.
"""

from pathlib import Path
from io import BytesIO
import base64
import os
import tkinter as tk
from tkinter import filedialog
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42
MAX_TRAIN_ROWS = 20_000
MAX_EVALUATION_ROWS = 10_000
RETURN_LABEL = "Return"
PURCHASE_LABEL = "Purchase"
RESULT_FILE = Path(__file__).resolve().parent / "clnresult.html"
CLEANED_FILE = Path(__file__).resolve().parent / "cleaned_retail_data.xlsx"

sns.set_theme(style="whitegrid")


def choose_workbook():
    """Open a native file picker, or accept a path for automated runs."""
    selected_path = os.environ.get("RETAIL_DATA_PATH")
    if not selected_path:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected_path = filedialog.askopenfilename(
            title="Select the original Online Retail II Excel workbook",
            filetypes=[("Excel workbooks", "*.xlsx"), ("All files", "*.*")],
        )
        root.destroy()

    if not selected_path:
        raise FileNotFoundError("No workbook selected. Run the script again and choose the original XLSX file.")

    workbook_path = Path(selected_path).expanduser().resolve()
    if not workbook_path.is_file() or workbook_path.suffix.lower() != ".xlsx":
        raise ValueError(f"Please select a valid .xlsx workbook: {workbook_path}")
    return workbook_path


def random_cap(frame, cap, seed):
    if len(frame) <= cap:
        return frame.copy()
    return frame.sample(n=cap, random_state=seed).copy()


def balance_training(frame, cap, seed):
    returns = frame[frame["TransactionType"].eq(RETURN_LABEL)]
    purchases = frame[frame["TransactionType"].eq(PURCHASE_LABEL)]
    per_class = min(len(returns), len(purchases), cap // 2)
    if per_class == 0:
        raise ValueError("Training partition must contain both Purchase and Return rows.")
    return pd.concat(
        [
            purchases.sample(n=per_class, random_state=seed),
            returns.sample(n=per_class, random_state=seed),
        ]
    ).sample(frac=1, random_state=seed).copy()


def make_pipeline(classifier, numeric_features, categorical_features):
    try:
        country_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        country_encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            ("country", country_encoder, categorical_features),
        ],
        sparse_threshold=0,
    )
    return Pipeline(
        [("preprocess", preprocessing), ("classifier", classifier)]
    )


def figure_as_html(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f'<img class="chart" src="data:image/png;base64,{encoded}" />'


def main():
    workbook_path = choose_workbook()
    print(f"Opening workbook: {workbook_path.name}", flush=True)
    sheets = {}
    with pd.ExcelFile(workbook_path) as workbook:
        if not workbook.sheet_names:
            raise ValueError("The selected workbook contains no readable worksheets.")
        for sheet_name in workbook.sheet_names:
            print(f"Reading worksheet: {sheet_name}", flush=True)
            sheets[sheet_name] = pd.read_excel(workbook, sheet_name=sheet_name)
            print(
                f"Read {len(sheets[sheet_name]):,} rows from {sheet_name}.",
                flush=True,
            )

    raw_data = pd.concat(
        [frame.assign(SourceSheet=name) for name, frame in sheets.items()],
        ignore_index=True,
        sort=False,
    )
    del sheets
    raw_data.columns = raw_data.columns.astype(str).str.strip()

    required_columns = {"Invoice", "StockCode", "Quantity", "InvoiceDate", "Price"}
    missing_columns = required_columns.difference(raw_data.columns)
    if missing_columns:
        raise ValueError(f"Required source columns are missing: {sorted(missing_columns)}")

    duplicate_count = int(
        raw_data.drop(columns=["SourceSheet"], errors="ignore").duplicated().sum()
    )
    raw_quantity = pd.to_numeric(raw_data["Quantity"], errors="coerce")
    raw_price = pd.to_numeric(raw_data["Price"], errors="coerce")
    raw_dates = pd.to_datetime(raw_data["InvoiceDate"], errors="coerce")
    invalid_quantity_values = int(
        (raw_data["Quantity"].notna() & raw_quantity.isna()).sum()
    )
    invalid_price_values = int(
        (raw_data["Price"].notna() & raw_price.isna()).sum()
    )
    invalid_date_values = int(
        (raw_data["InvoiceDate"].notna() & raw_dates.isna()).sum()
    )

    data = raw_data.copy()
    data["Quantity"] = pd.to_numeric(data["Quantity"], errors="coerce")
    data["Price"] = pd.to_numeric(data["Price"], errors="coerce")
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")
    original_rows = len(data)

    duplicate_mask = data.drop(columns=["SourceSheet"], errors="ignore").duplicated()
    duplicates_removed = int(duplicate_mask.sum())
    data = data.loc[~duplicate_mask].copy()

    required_values_missing = data[
        ["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price"]
    ].isna().any(axis=1)
    missing_required_removed = int(required_values_missing.sum())
    data = data.loc[~required_values_missing].copy()

    negative_price_removed = int(data["Price"].lt(0).sum())
    data = data.loc[data["Price"] >= 0].copy()
    zero_price_removed = int(data["Price"].eq(0).sum())
    data = data.loc[data["Price"] > 0].copy()
    data["TransactionType"] = np.where(
        data["Quantity"] < 0, RETURN_LABEL, PURCHASE_LABEL
    )
    data["AbsQuantity"] = data["Quantity"].abs()
    data["Month"] = data["InvoiceDate"].dt.month
    data["DayOfWeek"] = data["InvoiceDate"].dt.dayofweek
    data["Hour"] = data["InvoiceDate"].dt.hour
    country_column_added = "Country" not in data.columns
    if country_column_added:
        country_missing_filled = len(data)
        country_blank_filled = 0
        data["Country"] = "Unknown"
    else:
        country_missing_filled = int(data["Country"].isna().sum())
        country_blank_mask = (
            data["Country"].notna()
            & data["Country"].astype(str).str.strip().eq("")
        )
        country_blank_filled = int(country_blank_mask.sum())
    data["Country"] = (
        data["Country"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
        .replace("", "Unknown")
    )

    quantity_zero_retained = int(data["Quantity"].eq(0).sum())
    return_rows_retained = int(data["Quantity"].lt(0).sum())
    extreme_quantity_retained = int(data["Quantity"].abs().gt(100).sum())
    cleaning_table = pd.DataFrame(
        {
            "Check/action": [
                "Original rows",
                "Exact duplicate rows removed",
                "Rows missing or invalid in required fields removed",
                "Rows with negative price removed",
                "Zero-price rows removed (no-charge lines)",
                "Rows retained in Cleaned Data",
                "Missing Country values filled with Unknown",
                "Blank Country values filled with Unknown",
                "Zero-quantity rows retained (labeled Purchase)",
                "Negative-quantity rows retained (labeled Return)",
                "Rows with absolute Quantity over 100 retained",
            ],
            "Count": [
                original_rows,
                duplicates_removed,
                missing_required_removed,
                negative_price_removed,
                zero_price_removed,
                len(data),
                country_missing_filled,
                country_blank_filled,
                quantity_zero_retained,
                return_rows_retained,
                extreme_quantity_retained,
            ],
        }
    )

    with pd.ExcelWriter(CLEANED_FILE, engine="openpyxl") as writer:
        data.to_excel(writer, sheet_name="Cleaned Data", index=False)
    print(f"Saved cleaned data: {CLEANED_FILE} (Cleaned Data sheet)", flush=True)

    clean_data = pd.read_excel(
        CLEANED_FILE,
        sheet_name="Cleaned Data",
        dtype={"Invoice": str},
        parse_dates=["InvoiceDate"],
    )
    print(
        f"Reloaded {len(clean_data):,} rows from the cleaned worksheet for analysis.",
        flush=True,
    )

    cleaned_sheet_table = pd.DataFrame(
        [{"Sheet": "Cleaned Data", "Rows": len(clean_data), "Columns": len(clean_data.columns)}]
    )
    clean_profile = clean_data.drop(columns=["SourceSheet"], errors="ignore")
    quality_table = pd.DataFrame(
        {
            "Missing rows": clean_profile.isna().sum(),
            "Missing percent": (clean_profile.isna().mean() * 100).round(2),
            "Unique values": clean_profile.nunique(dropna=True),
        }
    ).sort_values("Missing rows", ascending=False)
    clean_dates = clean_data["InvoiceDate"]
    clean_class_counts = clean_data["TransactionType"].value_counts().reindex(
        [PURCHASE_LABEL, RETURN_LABEL], fill_value=0
    )

    figures = []
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    clean_class_counts.plot(
        kind="bar", ax=axes[0, 0], color=["steelblue", "indianred"]
    )
    axes[0, 0].set(title="Cleaned transaction labels", xlabel="Label", ylabel="Rows")
    axes[0, 0].tick_params(axis="x", rotation=0)
    clean_profile.isna().mean().mul(100).sort_values(ascending=False).head(10).plot(
        kind="bar", ax=axes[0, 1], color="darkorange"
    )
    axes[0, 1].set(title="Missing values in cleaned data (top 10)", xlabel="Field", ylabel="Missing (%)")
    axes[0, 1].tick_params(axis="x", rotation=45)
    clean_data["Quantity"].clip(lower=-100, upper=100).hist(
        bins=50, ax=axes[1, 0], color="slateblue"
    )
    axes[1, 0].set(
        title="Cleaned quantity distribution (display clipped at ±100)",
        xlabel="Quantity",
        ylabel="Rows",
    )
    clean_data["Country"].value_counts().head(10).sort_values().plot(
        kind="barh", ax=axes[1, 1], color="seagreen"
    )
    axes[1, 1].set(title="Top 10 countries in cleaned data", xlabel="Rows", ylabel="Country")
    plt.tight_layout()
    figures.append(("Cleaned data overview", figure_as_html(fig)))

    features = ["AbsQuantity", "Price", "Month", "DayOfWeek", "Hour", "Country"]
    numeric_features = ["AbsQuantity", "Price", "Month", "DayOfWeek", "Hour"]
    categorical_features = ["Country"]
    X = clean_data[features].copy()
    y = clean_data["TransactionType"].copy()
    groups = clean_data["Invoice"].astype(str).copy()

    outer_split = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )
    train_indices, test_indices = next(outer_split.split(X, y, groups))
    train_all = clean_data.iloc[train_indices].copy()
    test_all = clean_data.iloc[test_indices].copy()
    if not set(train_all["Invoice"].astype(str)).isdisjoint(
        set(test_all["Invoice"].astype(str))
    ):
        raise RuntimeError("Invoice groups unexpectedly overlap between train and test.")

    validation_split = GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=RANDOM_STATE
    )
    fit_indices, validation_indices = next(
        validation_split.split(
            train_all,
            train_all["TransactionType"],
            groups=train_all["Invoice"].astype(str),
        )
    )
    fit_pool = train_all.iloc[fit_indices].copy()
    validation_pool = train_all.iloc[validation_indices].copy()
    fit_data = balance_training(fit_pool, MAX_TRAIN_ROWS, RANDOM_STATE)
    train_sample = balance_training(train_all, MAX_TRAIN_ROWS, RANDOM_STATE + 1)
    validation_data = random_cap(
        validation_pool, MAX_EVALUATION_ROWS, RANDOM_STATE + 2
    )
    test_sample = random_cap(test_all, MAX_EVALUATION_ROWS, RANDOM_STATE + 3)

    X_fit = fit_data[features]
    y_fit = fit_data["TransactionType"]
    X_validation = validation_data[features]
    y_validation = validation_data["TransactionType"]

    validation_rows = []
    candidate_models = {}
    for neighbors in [3, 5, 7, 9]:
        name = f"KNN (k={neighbors})"
        model = make_pipeline(
            KNeighborsClassifier(
                n_neighbors=neighbors, weights="distance", n_jobs=-1
            ),
            numeric_features,
            categorical_features,
        )
        model.fit(X_fit, y_fit)
        prediction = model.predict(X_validation)
        score = f1_score(
            y_validation, prediction, pos_label=RETURN_LABEL, zero_division=0
        )
        validation_rows.append({"Model": name, "Validation Return F1": score})
        candidate_models[name] = model

    for smoothing in [1e-9, 1e-8, 1e-7, 1e-6]:
        name = f"Gaussian Naive Bayes (var_smoothing={smoothing:g})"
        model = make_pipeline(
            GaussianNB(var_smoothing=smoothing),
            numeric_features,
            categorical_features,
        )
        model.fit(X_fit, y_fit)
        prediction = model.predict(X_validation)
        score = f1_score(
            y_validation, prediction, pos_label=RETURN_LABEL, zero_division=0
        )
        validation_rows.append({"Model": name, "Validation Return F1": score})
        candidate_models[name] = model

    validation_table = pd.DataFrame(validation_rows).sort_values(
        "Validation Return F1", ascending=False
    )
    selected_names = {
        "KNN": validation_table[validation_table["Model"].str.startswith("KNN")]
        .iloc[0]["Model"],
        "Gaussian Naive Bayes": validation_table[
            validation_table["Model"].str.startswith("Gaussian Naive Bayes")
        ].iloc[0]["Model"],
    }

    X_train_final = train_sample[features]
    y_train_final = train_sample["TransactionType"]
    X_test_final = test_sample[features]
    y_test_final = test_sample["TransactionType"]
    final_estimators = {
        model_name: candidate_models[model_name]
        for model_name in selected_names.values()
    }
    final_rows = []
    final_reports = {}
    confusion_tables = {}
    roc_curves = {}

    for model_name, model in final_estimators.items():
        model.fit(X_train_final, y_train_final)
        prediction = model.predict(X_test_final)
        return_column = list(model.classes_).index(RETURN_LABEL)
        probabilities = model.predict_proba(X_test_final)[:, return_column]
        final_rows.append(
            {
                "Model": model_name,
                "Accuracy": accuracy_score(y_test_final, prediction),
                "Balanced accuracy": balanced_accuracy_score(y_test_final, prediction),
                "Return precision": precision_score(
                    y_test_final, prediction, pos_label=RETURN_LABEL, zero_division=0
                ),
                "Return recall": recall_score(
                    y_test_final, prediction, pos_label=RETURN_LABEL, zero_division=0
                ),
                "Return F1": f1_score(
                    y_test_final, prediction, pos_label=RETURN_LABEL, zero_division=0
                ),
                "Return ROC-AUC": (
                    roc_auc_score(y_test_final, probabilities)
                    if y_test_final.nunique() == 2
                    else np.nan
                ),
                "Return PR-AUC (average precision)": average_precision_score(
                    y_test_final.eq(RETURN_LABEL), probabilities
                ),
            }
        )
        final_reports[model_name] = pd.DataFrame(
            classification_report(
                y_test_final,
                prediction,
                labels=[PURCHASE_LABEL, RETURN_LABEL],
                output_dict=True,
                zero_division=0,
            )
        ).T
        confusion_tables[model_name] = pd.DataFrame(
            confusion_matrix(
                y_test_final,
                prediction,
                labels=[PURCHASE_LABEL, RETURN_LABEL],
            ),
            index=["Actual Purchase", "Actual Return"],
            columns=["Predicted Purchase", "Predicted Return"],
        )
        if y_test_final.nunique() == 2:
            false_positive_rate, true_positive_rate, _ = roc_curve(
                y_test_final.eq(RETURN_LABEL), probabilities
            )
            roc_curves[model_name] = (false_positive_rate, true_positive_rate)

    results = pd.DataFrame(final_rows).sort_values(
        "Return F1", ascending=False
    ).reset_index(drop=True)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    test_predictions = {}
    for axis, (model_name, model) in zip(axes[:2], final_estimators.items()):
        prediction = model.predict(X_test_final)
        matrix = confusion_matrix(
            y_test_final, prediction, labels=[PURCHASE_LABEL, RETURN_LABEL]
        )
        test_predictions[model_name] = prediction
        from sklearn.metrics import ConfusionMatrixDisplay
        ConfusionMatrixDisplay(
            matrix, display_labels=[PURCHASE_LABEL, RETURN_LABEL]
        ).plot(ax=axis, cmap="Blues", colorbar=False)
        axis.set_title(f"{model_name}\nConfusion matrix")
    for model_name, (false_positive_rate, true_positive_rate) in roc_curves.items():
        auc_value = results.loc[
            results["Model"].eq(model_name), "Return ROC-AUC"
        ].iloc[0]
        axes[2].plot(
            false_positive_rate,
            true_positive_rate,
            label=f"{model_name} (AUC={auc_value:.3f})",
        )
    axes[2].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    axes[2].set(
        title="Return ROC curves",
        xlabel="False positive rate",
        ylabel="True positive rate",
    )
    axes[2].legend(fontsize=8)
    plt.tight_layout()
    model_chart = figure_as_html(fig)

    best = results.iloc[0]
    findings = [
        f"The highest Return F1 in this holdout was {best['Model']} "
        f"(F1={best['Return F1']:.3f}, Return recall={best['Return recall']:.3f}, "
        f"Return precision={best['Return precision']:.3f}).",
        f"The test accuracy for that model was {best['Accuracy']:.3f}; it must be "
        "read alongside Return recall because Returns are a small minority class.",
        "These results classify recorded transactions using fields available in each "
        "row. They do not predict future returns.",
        "The label is defined by Quantity sign. Exact duplicates and rows with invalid "
        "required values were removed; zero-price no-charge lines were also excluded, "
        "while extreme quantities were retained.",
        "Training was balanced only within training partitions, while validation and "
        "test rows retain natural prevalence. Test evaluation uses a capped random "
        "sample of rows from invoice groups held out from training.",
        "Low Return precision means many predicted Returns may be false positives. "
        "The models and selected features are not ready for operational decisions "
        "without further feature and threshold investigation.",
    ]

    report_sections = [
        "<h1>Retail-Mind: Purchase vs Return Results (Cleaned Data)</h1>",
        "<p>Source: UCI Online Retail II. The task is retrospective classification "
        "of cleaned transaction rows; Return is defined as Quantity &lt; 0. "
        "This is not future-return prediction.</p>",
        f"<p><b>Source workbook:</b> {workbook_path.name} &nbsp; "
        f"<b>Cleaned data:</b> {CLEANED_FILE.name} &gt; Cleaned Data &nbsp; "
        f"<b>Run time:</b> {pd.Timestamp.now():%Y-%m-%d %H:%M}</p>",
        "<h2>Analyzed clean worksheet</h2>",
        cleaned_sheet_table.to_html(index=False, border=0),
        "<h2>Cleaned-data quality profile</h2>",
        f"<p>Rows × columns: {len(clean_data):,} × {len(clean_data.columns)}; "
        f"date coverage: {clean_dates.min()} to {clean_dates.max()}.</p>",
        quality_table.to_html(border=0),
        "<h2>Cleaned-data overview charts</h2>",
        figures[0][1],
        "<h2>Preprocessing and data-cleaning audit</h2>",
        "<p>The source workbook was concatenated across its worksheets. Exact "
        "duplicates were identified without the SourceSheet label; the first copy "
        "was kept. Required fields are Invoice, StockCode, Quantity, InvoiceDate, "
        "and Price. Non-empty Quantity and Price values were converted to numbers, "
        "and InvoiceDate values were parsed as dates; missing or unparseable required "
        "values were removed. Negative prices and zero-price no-charge lines were "
        "removed separately. Missing or blank Country values were replaced with "
        "Unknown. Counts for invalid source cells are shown "
        "separately below and may overlap with each other or with duplicate rows.</p>",
        cleaning_table.to_html(index=False, border=0),
        "<h3>Invalid source values detected before filtering</h3>",
        pd.DataFrame(
            {
                "Field": ["Quantity", "Price", "InvoiceDate"],
                "Non-empty values that failed conversion": [
                    invalid_quantity_values,
                    invalid_price_values,
                    invalid_date_values,
                ],
            }
        ).to_html(index=False, border=0),
        "<p>Negative quantities are retained and define Returns; zero quantities "
        "are retained and labeled Purchase. Zero-price lines are removed because they "
        "have no transaction value for this paid retail analysis. Quantities with "
        "absolute value over 100 are retained. The ±100 quantity clipping applies only to the "
        "cleaned-data histogram for display; it does not alter cleaned values. No "
        "upper-price or quantity outlier filter is applied. The classifier uses "
        "absolute quantity and derived date fields, with Country one-hot encoded; "
        "customer ID, invoice ID, product code, description, and raw Quantity are "
        "not model inputs.</p>",
        "<p>All quality profiles, overview charts, model features, labels, invoice-group "
        "splits, validation, and final evaluation below use rows reloaded from the "
        "Cleaned Data worksheet in "
        f"{CLEANED_FILE.name}.</p>",
        "<h2>Validation settings comparison</h2>",
        "<p>Settings are selected by Return F1 on validation data; the final test "
        "partition is not used for selection.</p>",
        validation_table.round(4).to_html(index=False, border=0),
        "<h2>Final holdout metrics</h2>",
        f"<p>Cleaned rows: {len(clean_data):,}; training partition: "
        f"{len(train_all):,} rows across {train_all['Invoice'].nunique():,} invoices; "
        f"held-out test partition: {len(test_all):,} rows across "
        f"{test_all['Invoice'].nunique():,} invoices. The balanced model-training "
        f"sample contains {len(train_sample):,} rows. Validation sample: "
        f"{len(validation_data):,}; final test sample: {len(test_sample):,}. "
        f"Return prevalence: cleaned data {y.eq(RETURN_LABEL).mean():.2%}; "
        f"test sample {y_test_final.eq(RETURN_LABEL).mean():.2%}.</p>",
        results.round(4).to_html(index=False, border=0),
        "<h2>Confusion matrices</h2>",
    ]
    for model_name, matrix in confusion_tables.items():
        report_sections.append(f"<h3>{model_name}</h3>")
        report_sections.append(matrix.to_html(border=0))
    report_sections.extend(["<h2>Per-class reports</h2>"])
    for model_name, report in final_reports.items():
        report_sections.append(f"<h3>{model_name}</h3>")
        report_sections.append(report.round(4).to_html(border=0))
    report_sections.extend(
        ["<h2>Confusion matrix and ROC charts</h2>", model_chart, "<h2>Findings and limitations</h2>"]
    )
    report_sections.append(
        "<ul>" + "".join(f"<li>{item}</li>" for item in findings) + "</ul>"
    )
    report_sections.append(
        "<p>Apriori and FP-Growth are not part of this classification analysis; "
        "they answer a separate market-basket question.</p>"
    )

    html_report = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Retail-Mind Results</title>
<style>
body{font-family:Segoe UI,Arial,sans-serif;max-width:1200px;margin:32px auto;padding:0 20px;color:#222}
h1,h2{color:#18324b}h2{margin-top:32px}table{border-collapse:collapse;margin:12px 0 24px;width:auto;max-width:100%}
th,td{border:1px solid #ccd3da;padding:7px 10px;text-align:right}th{background:#eaf0f5}td:first-child,th:first-child{text-align:left}
.chart{display:block;max-width:100%;height:auto;margin:16px auto 28px}li{margin:8px 0}p{line-height:1.5}
</style>
</head>
<body>
""" + "\n".join(report_sections) + "\n</body>\n</html>"
    RESULT_FILE.write_text(html_report, encoding="utf-8")
    print(f"Analysis complete. All tables, charts, metrics, and findings are in: {RESULT_FILE}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
    try:
        main()
    except KeyboardInterrupt:
        print(
            "Analysis canceled before completion. Workbook loading can take several minutes; "
            "rerun and let each worksheet finish reading.",
            flush=True,
        )

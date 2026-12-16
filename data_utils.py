from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "cleaned_data" / "cleaned_data.csv"
OUTPUT_DIR = ROOT / "outputs"

TARGET = "TransactionType"
FEATURES = [
    "AbsQuantity",
    "Price",
    "AbsTotalAmount",
    "Month",
    "DayOfWeek",
    "Hour"
]
METRIC_AVERAGE = "weighted average across Purchase and Return classes"


def build_model_result(model_name, metrics, X_train, X_test):
    """Add shared experiment details to a model's scores."""

    return {
        "model": model_name,
        "task": "Classify each transaction as Purchase or Return",
        "target": TARGET,
        "features": ", ".join(FEATURES),
        "metric_average": METRIC_AVERAGE,
        "training_samples": len(X_train),
        "test_samples": len(X_test),
        **metrics
    }


def prepare_data():
    """Balance Purchase/Return rows and create a stratified, reproducible 80/20 split."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATA_PATH}\n"
            "Place source files in data/Orginal Data and run data_cleaning.py first."
        )

    df = pd.read_csv(DATA_PATH)

    required = ["Quantity", "Price", "InvoiceDate"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    if "TotalAmount" in df.columns:
        df["TotalAmount"] = pd.to_numeric(df["TotalAmount"], errors="coerce")
    else:
        df["TotalAmount"] = df["Quantity"] * df["Price"]

    # Negative quantities represent returns; nonnegative quantities are purchases.
    df["TransactionType"] = np.where(
        df["Quantity"] < 0, "Return", "Purchase"
    )

    # Derive the numeric inputs used by all three classifiers.
    df["AbsQuantity"] = df["Quantity"].abs()
    df["AbsTotalAmount"] = df["TotalAmount"].abs()
    df["Month"] = df["InvoiceDate"].dt.month
    df["DayOfWeek"] = df["InvoiceDate"].dt.dayofweek
    df["Hour"] = df["InvoiceDate"].dt.hour

    data = df[FEATURES + [TARGET]].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    # Use equal class counts, capped at 15,000 transactions per class.
    counts = data[TARGET].value_counts()
    if not {"Purchase", "Return"}.issubset(set(counts.index)):
        raise ValueError("Dataset must contain both Purchase and Return classes.")

    sample_size = min(15000, int(counts.min()))

    balanced = pd.concat([
        data[data[TARGET] == "Purchase"].sample(
            n=sample_size, random_state=42
        ),
        data[data[TARGET] == "Return"].sample(
            n=sample_size, random_state=42
        )
    ], ignore_index=True)

    balanced = balanced.sample(frac=1, random_state=42).reset_index(drop=True)

    X = balanced[FEATURES]
    y = balanced[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    OUTPUT_DIR.mkdir(exist_ok=True)
    return X_train, X_test, y_train, y_test

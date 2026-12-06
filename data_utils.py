from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "cleaned_data" / "cleaned_data.csv"
OUTPUT_DIR = ROOT / "outputs"

FEATURES = [
    "AbsQuantity",
    "Price",
    "AbsTotalAmount",
    "Month",
    "DayOfWeek",
    "Hour"
]

def prepare_data():
    """Load the cleaned retail CSV and create one reproducible train/test split."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Run the data_cleaning.py script after placing a dataset in the data folder."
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

    # Same target definition used in the team's KNN and Decision Tree work.
    df["TransactionType"] = np.where(
        df["Quantity"] < 0, "Return", "Purchase"
    )

    # Same six features used in the uploaded KNN code.
    df["AbsQuantity"] = df["Quantity"].abs()
    df["AbsTotalAmount"] = df["TotalAmount"].abs()
    df["Month"] = df["InvoiceDate"].dt.month
    df["DayOfWeek"] = df["InvoiceDate"].dt.dayofweek
    df["Hour"] = df["InvoiceDate"].dt.hour

    data = df[FEATURES + ["TransactionType"]].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    # Same balancing approach: up to 15,000 observations per class.
    counts = data["TransactionType"].value_counts()
    if not {"Purchase", "Return"}.issubset(set(counts.index)):
        raise ValueError("Dataset must contain both Purchase and Return classes.")

    sample_size = min(15000, int(counts.min()))

    balanced = pd.concat([
        data[data["TransactionType"] == "Purchase"].sample(
            n=sample_size, random_state=42
        ),
        data[data["TransactionType"] == "Return"].sample(
            n=sample_size, random_state=42
        )
    ], ignore_index=True)

    balanced = balanced.sample(frac=1, random_state=42).reset_index(drop=True)

    X = balanced[FEATURES]
    y = balanced["TransactionType"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    OUTPUT_DIR.mkdir(exist_ok=True)
    return X_train, X_test, y_train, y_test

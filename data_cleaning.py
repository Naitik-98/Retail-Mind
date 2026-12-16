
import pandas as pd
import hashlib
from pathlib import Path
import matplotlib.pyplot as plt

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
ORIGINAL_DATA_DIR = DATA_DIR / "Orginal Data"
SOURCE_EXTENSIONS = {".csv", ".xlsx", ".xls"}

CLEANED_DIR = DATA_DIR / "cleaned_data"
CLEANED_FILE = CLEANED_DIR / "cleaned_data.csv"

OUTPUT_DIR = BASE_DIR / "outputs"

REPORT_FILE = OUTPUT_DIR / "cleaning_report.txt"
SUMMARY_FILE = OUTPUT_DIR / "cleaning_summary.csv"
COLUMN_STATS_FILE = OUTPUT_DIR / "column_statistics.csv"
MISSING_PLOT = OUTPUT_DIR / "missing_values.png"


# ==========================================
# 2. FIND SOURCE DATASET
# ==========================================

def find_source_files():
    """Find all supported source datasets in the original-data directory."""

    if not ORIGINAL_DATA_DIR.exists():
        raise FileNotFoundError(
            f"Original-data directory not found: {ORIGINAL_DATA_DIR}"
        )

    candidates = sorted(
        path for path in ORIGINAL_DATA_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SOURCE_EXTENSIONS
    )

    if not candidates:
        supported = ", ".join(sorted(SOURCE_EXTENSIONS))
        raise FileNotFoundError(
            f"No source datasets found in {ORIGINAL_DATA_DIR}. "
            f"Add one or more files with these types: {supported}."
        )

    return candidates


def get_files_hash(file_paths):
    """Generate a fingerprint for all source files in a stable order."""

    sha256 = hashlib.sha256()
    for file_path in sorted(file_paths):
        sha256.update(file_path.name.encode("utf-8"))
        with open(file_path, "rb") as file:
            for chunk in iter(lambda: file.read(4096), b""):
                sha256.update(chunk)

    return sha256.hexdigest()


def summarize_columns(data):
    """Return min/max/average for numeric columns and frequencies otherwise."""

    rows = []
    for column in data.columns:
        values = data[column].dropna()
        if values.empty:
            highest = lowest = average = "N/A"
        elif pd.api.types.is_numeric_dtype(values) or pd.api.types.is_datetime64_any_dtype(values):
            highest = values.max()
            lowest = values.min()
            average = values.mean()
        else:
            frequencies = values.value_counts()
            highest = frequencies.index[0]
            lowest = frequencies.index[-1]
            average = "N/A"

        rows.append({
            "Column": column,
            "Highest Value (or Most Frequent)": highest,
            "Lowest Value (or Least Frequent)": lowest,
            "Average Value": average
        })

    return pd.DataFrame(rows)


def load_original_data(source_files):
    """Combine every CSV and every sheet from all source workbooks."""

    data_frames = []
    for source_file in source_files:
        if source_file.suffix.lower() == ".csv":
            data_frames.append(pd.read_csv(source_file))
            continue

        sheets = pd.read_excel(source_file, sheet_name=None)
        data_frames.extend(sheets.values())

    return pd.concat(data_frames, ignore_index=True, sort=False)


# ==========================================
# 4. CLEAN DATA
# ==========================================

def clean_data(data):

    original_rows = len(data)
    original_columns = len(data.columns)

    # Standardize column names
    data.columns = data.columns.str.strip()

    # Remove completely duplicated rows
    duplicates = data.duplicated().sum()
    data = data.drop_duplicates().copy()

    # Required columns for this project
    required_columns = [
        "Invoice",
        "StockCode",
        "Quantity",
        "InvoiceDate",
        "Price"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns are missing: {missing_columns}"
        )

    # Convert numerical columns
    data["Quantity"] = pd.to_numeric(
        data["Quantity"], errors="coerce"
    )

    data["Price"] = pd.to_numeric(
        data["Price"], errors="coerce"
    )

    data["TotalAmount"] = data["Quantity"] * data["Price"]

    # Convert date column
    data["InvoiceDate"] = pd.to_datetime(
        data["InvoiceDate"], errors="coerce"
    )

    # Remove rows missing essential information
    missing_required = data[
        required_columns
    ].isnull().any(axis=1).sum()

    data = data.dropna(
        subset=required_columns
    ).copy()

    # Remove invalid negative prices.
    # Keep negative quantities because they represent returns.
    invalid_prices = (data["Price"] < 0).sum()

    data = data[data["Price"] >= 0].copy()

    # Remove rows without a valid product code
    data["StockCode"] = data["StockCode"].astype(str).str.strip()

    invalid_stock_codes = (
        data["StockCode"].eq("").sum()
    )

    data = data[data["StockCode"] != ""].copy()

    # Clean text descriptions
    if "Description" in data.columns:
        data["Description"] = (
            data["Description"]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
        )

    # ======================================
    # 5. FEATURE ENGINEERING
    # ======================================

    data["AbsQuantity"] = data["Quantity"].abs()

    data["AbsTotalAmount"] = (
        data["Quantity"] * data["Price"]
    ).abs()

    data["Month"] = data["InvoiceDate"].dt.month

    data["DayOfWeek"] = data["InvoiceDate"].dt.dayofweek

    data["Hour"] = data["InvoiceDate"].dt.hour

    # Target variable
    data["TransactionType"] = data["Quantity"].apply(
        lambda quantity: (
            "Return" if quantity < 0 else "Purchase"
        )
    )

    # Keep the original Quantity and other columns.
    # The model utility can select the required features later.

    cleaning_info = {
        "Original Rows": original_rows,
        "Original Columns": original_columns,
        "Duplicate Rows Removed": int(duplicates),
        "Rows Missing Required Values": int(missing_required),
        "Rows With Negative Price Removed": int(invalid_prices),
        "Invalid Stock Codes Removed": int(invalid_stock_codes),
        "Final Rows": len(data),
        "Final Columns": len(data.columns)
    }

    return data, cleaning_info


# ==========================================
# 6. SAVE CLEANED DATA AND EVIDENCE
# ==========================================

def save_cleaning_evidence(
    cleaned_data, info, current_hash, source_files, original_data
):

    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save cleaned dataset separately
    cleaned_data.to_csv(
        CLEANED_FILE,
        index=False
    )

    # Save source fingerprint
    hash_file = CLEANED_DIR / "source_hash.txt"
    hash_file.write_text(current_hash)

    # Save cleaning report
    with open(REPORT_FILE, "w", encoding="utf-8") as report:

        report.write("RETAILMIND - DATA CLEANING REPORT\n")
        report.write("=" * 40 + "\n\n")
        report.write("Source files merged:\n")
        for source_file in source_files:
            report.write(f"- {source_file.name}\n")
        report.write("\n")

        for key, value in info.items():
            report.write(f"{key}: {value}\n")

        report.write("\nCleaning operations:\n")
        report.write("- Standardized column names\n")
        report.write("- Removed duplicate rows\n")
        report.write("- Removed rows missing required values\n")
        report.write("- Removed records with negative prices\n")
        report.write("- Standardized product descriptions\n")
        report.write("- Created numerical features\n")
        report.write("- Created TransactionType target\n")

        report.write(
            "\nNegative Quantity records were retained "
            "to represent returns.\n"
        )

    column_statistics = summarize_columns(cleaned_data)
    with open(REPORT_FILE, "a", encoding="utf-8") as report:
        report.write("\nPer-column values after cleaning:\n")
        report.write(column_statistics.to_string(index=False))
        report.write("\n")

    column_statistics.to_csv(COLUMN_STATS_FILE, index=False)

    # Save summary as CSV
    summary = pd.DataFrame(
        list(info.items()),
        columns=["Cleaning Metric", "Value"]
    )

    summary.to_csv(SUMMARY_FILE, index=False)

    # Create missing-value comparison chart using the merged source data.
    missing_before = original_data.isnull().sum()
    missing_after = cleaned_data.isnull().sum()

    comparison = pd.DataFrame({
        "Before Cleaning": missing_before,
        "After Cleaning": missing_after
    }).fillna(0)

    comparison.plot(
        kind="bar",
        figsize=(12, 6)
    )

    plt.title("Missing Values Before and After Cleaning")
    plt.ylabel("Number of Missing Values")
    plt.xlabel("Dataset Columns")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    plt.savefig(MISSING_PLOT)
    plt.close()


# ==========================================
# 7. MAIN CLEANING PROCESS
# ==========================================

def main():

    print("\n===== RETAILMIND DATA CLEANING =====")

    try:
        source_files = find_source_files()
    except FileNotFoundError as error:
        print(f"ERROR: {error}")
        return

    current_hash = get_files_hash(source_files)
    print(f"\nSource datasets found: {len(source_files)}")
    for source_file in source_files:
        print(f"- {source_file.name}")
    print("Loading and merging source datasets...")

    original_data = load_original_data(source_files)
    print(f"Merged source rows: {len(original_data)}")

    print("Cleaning dataset...")

    cleaned_data, cleaning_info = clean_data(original_data)

    print("Saving cleaned dataset and evidence...")

    save_cleaning_evidence(
        cleaned_data,
        cleaning_info,
        current_hash,
        source_files,
        original_data
    )

    print("\n===== CLEANING COMPLETED =====")

    print(f"Original rows: {cleaning_info['Original Rows']}")
    print(f"Cleaned rows: {cleaning_info['Final Rows']}")
    print("\nPer-column values after cleaning:")
    print(summarize_columns(cleaned_data).to_string(index=False))

    print(f"\nCleaned dataset saved at:\n{CLEANED_FILE}")
    print(f"Column statistics saved at:\n{COLUMN_STATS_FILE}")
    print("\nEvidence saved in outputs folder.")


if __name__ == "__main__":
    main()

# Retail-Mind

Retail-Mind analyzes the UCI Online Retail II Excel workbook and creates an HTML report with data-quality summaries, charts, and purchase/return classification results.

## Requirements

- Python 3
- `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, and `openpyxl`
- `tkinter` for the workbook selection dialog (usually included with standard Python installations)

Install the Python packages with:

```sh
python -m pip install pandas numpy scikit-learn matplotlib seaborn openpyxl
```

## Run

Run either script from the project directory:

```sh
python retailmind.py
```

or:

```sh
python cln_retailmind.py
```

Choose the original UCI Online Retail II `.xlsx` workbook in the file dialog. For automated runs, set `RETAIL_DATA_PATH` to the workbook path before launching a script.

## Outputs

- `retailmind.py` writes `result.html` in the project directory.
- `cln_retailmind.py` writes `clnresult.html` and also saves cleaned data as `cleaned_retail_data.xlsx` in the project directory.

`retailmind.py` analyzes the original workbook and writes `result.html`. `cln_retailmind.py` preprocesses the source data, writes the result to the `Cleaned Data` worksheet in `cleaned_retail_data.xlsx`, reloads that worksheet, and uses the reloaded rows for feature creation, model training, validation, and evaluation. Its `clnresult.html` includes counts and descriptions of the cleaning steps.

The cleaned variant removes exact duplicate rows (ignoring the source-sheet label), rows missing or invalid in required fields (`Invoice`, `StockCode`, `Quantity`, `InvoiceDate`, and `Price`), and rows with negative prices. It fills missing or blank countries with `Unknown`. Returns (negative quantities), zero prices, zero quantities, and quantities with absolute values over 100 are retained; the ±100 clipping is only for the original-data histogram. The selected input workbook is not modified. Both HTML reports are standalone and include their charts.

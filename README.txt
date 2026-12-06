RETAILMIND - DATA MINING PROJECT

1. Place one dataset in the `data` folder. Supported formats are CSV, XLSX,
   and XLS. Excel workbooks may contain multiple sheets; every sheet is read
   and combined.

(You can download our trained dataset by clicking here https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip)

2. Install all dependencies:

   py -m pip install -r requirements.txt

3. Generate the cleaned dataset and cleaning reports:

   py data_cleaning.py

   The cleaned file is always overwritten at:
   `data/cleaned_data/cleaned_data.csv`

4. Run all models using that cleaned file:

   py main.py

Outputs
=======

Every model reads the shared cleaned dataset through `data_utils.py`.
Running `main.py` overwrites the generated reports, JSON/CSV metrics,
confusion matrices, comparison graphs, and model visualizations in `outputs`.

Models
======

- K-nearest neighbors: K-value comparison, confusion matrix, and report
- Decision tree: depth comparison, confusion matrix, tree visualization, and report
- Gaussian naive Bayes: performance graph, confusion matrix, and report
- Final model comparison: CSV, JSON, and graph


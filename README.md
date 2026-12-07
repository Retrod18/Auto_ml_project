# AutoML Pipeline Demo

AutoML Pipeline Demo is a Streamlit app for exploring a tabular dataset, trying
several models, and downloading an HTML report. Upload a CSV or XLSX file and
choose a target column for classification or regression. Choose
**None (Unsupervised)** to try clustering.

## Run locally

From the repository root, use Python 3.11 and install the dependencies.

```sh
python -m pip install -r requirements.txt
python -m streamlit run src/main.py
```

## Read the results

For classification and regression, rows with missing target values are excluded.
Feature cleaning preserves the original target values on the remaining rows.

The report ranks models by classification accuracy, regression R², or
clustering silhouette score, depending on the task. Higher scores rank first,
including negative R² values. A negative R² means the model scored below a
constant predictor based on the mean of the test targets.

An undefined metric appears as **N/A**. R² requires at least two test samples.
A silhouette score requires at least two distinct labels and fewer labels than
samples. Models with unavailable scores are skipped when ranking the results.

## Run the tests

```sh
python -m unittest discover -s tests -v
```

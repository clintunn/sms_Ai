# Run `data/compare_model.py` on Windows (PowerShell)

## What the script does

[`data/compare_model.py`](data/compare_model.py) trains and compares five scikit-learn classifiers (Naive Bayes, Logistic Regression, Linear SVM, Random Forest, KNN) on TF-IDF features from the same split of your dataset. It:

- **Reads** `data/cleaned_dataset.csv` (columns **`text`** and **`label`**, binary labels **0** / **1**).
- **Writes** `model/model_comparison_report.txt`.
- **Saves** `model/vectorizer.pkl` plus per-model files like `model/model_naive_bayes.pkl`, `model/model_logistic_regression.pkl`, etc.

The script must be run from the **project root** (the folder that contains `app.py` and the `data/` directory), not from inside `data/`.

---

## Prerequisites

1. **Windows** with **Python 3.10+** recommended (3.11 or 3.12 is fine). Check in PowerShell:

   ```powershell
   python --version
   ```

   If `python` is not found, try `py --version` (Python launcher). Install from [python.org/downloads](https://www.python.org/downloads/) and ensure **“Add python.exe to PATH”** is checked during setup.

2. **Data file**: `data\cleaned_dataset.csv` must exist. If you received the folder **without** that file, you must either:

   - Receive a copy of `cleaned_dataset.csv` in `data/`, or  
   - Run [`data/prepare_data.py`](data/prepare_data.py) first (requires `data\CEAS_08.csv` and `data\Phishing_Email.csv` as in that script).

---

## One-time setup (virtual environment)

In **PowerShell**, go to the **`ai-service`** folder (adjust the path to match where you extracted the folder):

```powershell
cd "C:\Path\To\ai-service"
```

Create and activate a venv:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If activation is blocked with an execution-policy error, run once (current user only):

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then activate again.

Install dependencies from the project root:

```powershell
pip install -r requirements.txt
```

(`scikit-learn`, `pandas`, and `joblib` are what this script needs; the rest of `requirements.txt` is harmless.)

---

## Run the comparison

**Important:** Your current directory must be **`ai-service`** (the folder that contains `app.py`).

With venv activated:

```powershell
cd "C:\Path\To\ai-service"
python data\compare_model.py
```

(On Windows, both `data/compare_model.py` and `data\compare_model.py` work in PowerShell.)

The terminal will print progress (`Training Naive Bayes...`, etc.), then a line like **Report written to model/model_comparison_report.txt** and “Saved …” lines for each `.pkl` file.

---

## Where to find results

| Output | Location |
|--------|----------|
| Full metrics report | `model\model_comparison_report.txt` |
| Shared vectorizer | `model\vectorizer.pkl` |
| One file per model | `model\model_*.pkl` |

Open the report in Notepad or any editor.

---

## Troubleshooting (common on Windows)

| Issue | What to do |
|-------|------------|
| `FileNotFoundError` for `data/cleaned_dataset.csv` | Add `cleaned_dataset.csv` under `data\`, or run `python data\prepare_data.py` from the project root after placing the raw CSVs expected by [`prepare_data.py`](data/prepare_data.py). |
| `python` not found | Use `py` launcher: `py -3 -m venv venv`, then `py -3 data\compare_model.py`; or fix PATH after installing Python. |
| Script “works” from wrong folder | `cd` to the folder that contains **`app.py`** before running; do not `cd data` first. |
| Slow run | Random Forest / KNN on large data can take a while; `n_jobs=-1` uses multiple cores on Windows. |

---

## Optional: prepare data first (only if `cleaned_dataset.csv` is missing)

From project root, with raw files in `data\` as required by [`prepare_data.py`](data/prepare_data.py):

```powershell
python data\prepare_data.py
```

Then run `python data\compare_model.py` as above.

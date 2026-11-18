# sms_Ai

FastAPI service that classifies a piece of text as **PHISHING** or **SAFE**. It loads a scikit-learn model and TF-IDF vectorizer from `model/`, and returns the predicted label, confidence, and phishing probability.

This is the AI service that [sms-backend](https://github.com/clintunn/sms-backend) can call for phishing screening (`AI_SERVICE_URL` should point at this app's base URL, which exposes `POST /predict`). The matching UI lives in [sms-frontend](https://github.com/clintunn/sms-frontend).

A longer Mac-oriented runbook is in [GETTING_STARTED.md](GETTING_STARTED.md).

## Tech stack

- Python, FastAPI, Uvicorn, Pydantic
- scikit-learn, joblib, pandas

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Health check |
| `POST` | `/predict` | Body: `{ "text": "..." }`. Response includes `prediction` (`PHISHING` or `SAFE`), `confidence`, `phishing_probability`, and `model_file`. |

## Models

`app.py` loads `model/vectorizer.pkl` and, in this order, a classifier from:

1. `MODEL_PATH`, if set
2. `model/model_logistic_regression.pkl` (written by `data/compare_model.py`)
3. `model/model.pkl` (written by `data/train.py`, Multinomial Naive Bayes)

`data/compare_model.py` trains and compares Naive Bayes, Logistic Regression, Linear SVM, Random Forest, and KNN on the same TF-IDF features, and writes `model/model_comparison_report.txt`. Evaluation output from `data/train.py` is in `model/evaluation_report.txt`.

## Run locally

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Optional: copy `.env.example` to `.env` and set `MODEL_PATH` to a specific `.pkl` file to override the default model.

The API is then at `http://127.0.0.1:8000`. Interactive docs are at `/docs`.

## Retrain (optional)

Raw CSVs and `data/cleaned_dataset.csv` are gitignored. To rebuild the dataset you need `data/CEAS_08.csv` and `data/Phishing_Email.csv`, then run these from the repo root (not from inside `data/`):

```bash
python data/prepare_data.py
python data/compare_model.py   # preferred; writes model_logistic_regression.pkl and the other comparison models
# or
python data/train.py           # Naive Bayes only, writes model/model.pkl
python data/test.py            # quick check against model/model.pkl
```

`COMPARE_MODEL_WINDOWS.md` has notes for running the comparison script on Windows.

## Project structure

```
app.py                 # FastAPI app
requirements.txt
data/                  # prepare, train, compare, and test scripts
model/                 # saved models, vectorizer, and evaluation reports
```

Built by Clinton Nkamigbo · https://clinton-nkamigbo.vercel.app

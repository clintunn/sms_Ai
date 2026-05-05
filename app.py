import os
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel
import joblib

# LOAD MODEL — prefer Logistic Regression from compare_model.py; fallback to legacy model.pkl (e.g. train.py Naive Bayes)
_MODEL_DIR = Path(__file__).resolve().parent / "model"


def _pick_model_path() -> Path:
    explicit = os.getenv("MODEL_PATH")
    if explicit:
        return Path(explicit)
    lr = _MODEL_DIR / "model_logistic_regression.pkl"
    legacy = _MODEL_DIR / "model.pkl"
    if lr.is_file():
        return lr
    if legacy.is_file():
        return legacy
    raise FileNotFoundError(
        "No trained model found. Expected model/model_logistic_regression.pkl "
        "(run: python data/compare_model.py from project root) or model/model.pkl (run: python data/train.py)."
    )


model_path = _pick_model_path()
model = joblib.load(model_path)
vectorizer = joblib.load(_MODEL_DIR / "vectorizer.pkl")

# INIT APP
app = FastAPI(
    title="Phishing Detection AI",
    description="Phishing vs safe classification. Loads model/model_logistic_regression.pkl by default "
    f"(active file: {model_path.name}). Set MODEL_PATH to override.",
    version="1.0",
)

# REQUEST SCHEMA
class PredictionRequest(BaseModel):
    text: str

# ROOT ENDPOINT
@app.get("/")
def root():
    return {"message": "AI Service is running 🚀"}

# PREDICTION ENDPOINT
@app.post("/predict")
def predict(data: PredictionRequest):
    transformed = vectorizer.transform([data.text])
    pred_label = int(model.predict(transformed)[0])
    proba = model.predict_proba(transformed)[0]
    # Confidence = predicted-class probability (works for binary 0/1 labels)
    confidence = float(proba[pred_label])

    return {
        "prediction": "PHISHING" if pred_label == 1 else "SAFE",
        "confidence": confidence,
        "phishing_probability": float(proba[1]),
        "model_file": model_path.name,
    }
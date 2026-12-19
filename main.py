from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np

app = FastAPI(
    title="Breast Cancer KNN Prediction API",
    description="FastAPI service for predicting malignant vs benign breast cancer using a trained KNN model.",
    version="1.0.0",
)

# Load trained scaler, KNN model, and feature names
bundle = joblib.load("model.joblib")
scaler = bundle["scaler"]
model = bundle["model"]
feature_names = bundle["feature_names"]


class PredictionInput(BaseModel):
    features: list[float] = Field(
        ...,
        min_length=30,
        max_length=30,
        description="30 numeric features from the Wisconsin Breast Cancer dataset in exact order.",
    )


@app.get("/")
def root():
    return {
        "status": "ok",
        "message": "Breast Cancer KNN API is running. Send a POST request to /predict with 30 features.",
        "feature_count": len(feature_names),
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/features")
def get_features():
    return {
        "count": len(feature_names),
        "features": feature_names,
    }


@app.post("/predict")
def predict(payload: PredictionInput):
    if len(payload.features) != len(feature_names):
        raise HTTPException(
            status_code=400,
            detail=f"Expected {len(feature_names)} features, got {len(payload.features)}.",
        )

    arr = np.array(payload.features, dtype=float).reshape(1, -1)
    arr_scaled = scaler.transform(arr)

    pred_raw = int(model.predict(arr_scaled)[0])
    probs = model.predict_proba(arr_scaled)[0]

    # Dataset mapping: 0 = malignant, 1 = benign
    malignant_prob = float(probs[0])
    benign_prob = float(probs[1])
    diagnosis = "malignant" if pred_raw == 0 else "benign"

    return {
        "diagnosis": diagnosis,
        "raw_target": pred_raw,
        "medical_label": 1 if diagnosis == "malignant" else 0,
        "malignant_probability": round(malignant_prob, 4),
        "benign_probability": round(benign_prob, 4),
    }
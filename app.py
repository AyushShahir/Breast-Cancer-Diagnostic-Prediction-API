from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse
import joblib
import pandas as pd
from pydantic import BaseModel
from sklearn.datasets import load_breast_cancer

app = FastAPI(
    title="Breast Cancer Diagnostic Prediction API",
    description="FastAPI service backed by a tuned Random Forest model serialized with joblib.",
    version="1.0.0",
)

bundle = joblib.load("breast_cancer_model.joblib")
model = bundle["model"]
scaler = bundle["scaler"]
feature_names = bundle["feature_names"]
class_labels = bundle["class_labels"]

_bc_data = load_breast_cancer(as_frame=True).data


class PredictionRequest(BaseModel):
    features: dict[str, float]


@app.get("/", response_class=HTMLResponse)
def root():
    return FileResponse("templates/index.html")


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "num_features_expected": len(feature_names),
    }


@app.get("/features")
def get_features():
    return {"feature_names": feature_names}


@app.get("/sample")
def get_sample():
    row = _bc_data.sample(1).iloc[0]
    return {"features": {col: round(float(row[col]), 6) for col in feature_names}}


@app.post("/predict")
def predict(request: PredictionRequest):
    missing = [col for col in feature_names if col not in request.features]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required features: {missing}",
        )

    ordered_row = {col: float(request.features[col]) for col in feature_names}
    input_df = pd.DataFrame([ordered_row], columns=feature_names)
    scaled_input = scaler.transform(input_df)

    pred_class = int(model.predict(scaled_input)[0])
    probabilities = model.predict_proba(scaled_input)[0]

    return {
        "prediction": pred_class,
        "diagnosis": class_labels[pred_class],
        "confidence": round(float(probabilities[pred_class]), 4),
        "probabilities": {
            "malignant_0": round(float(probabilities[0]), 4),
            "benign_1": round(float(probabilities[1]), 4),
        },
    }

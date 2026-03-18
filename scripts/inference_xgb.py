# inference_xgb.py
import os
import joblib
import pandas as pd
import io
import json
import xgboost as xgb
import numpy as np

# -------------------------------
# Load model
# -------------------------------
def model_fn(model_dir):
    """Load the trained XGBoost model from model_dir"""
    model_path = os.path.join(model_dir, "model.joblib")
    model = joblib.load(model_path)
    return model

# -------------------------------
# Input processing
# -------------------------------
def input_fn(request_body, content_type="text/csv"):
    """Parse CSV or JSON input into a numeric DataFrame"""
    if content_type == "text/csv":
        df = pd.read_csv(io.StringIO(request_body) if isinstance(request_body, str) else request_body)
    elif content_type == "application/json":
        df = pd.DataFrame(json.loads(request_body))
    else:
        raise ValueError(f"Unsupported content type: {content_type}")
    
    # Ensure all columns are numeric (XGBoost requires numeric)
    df = df.apply(pd.to_numeric, errors='coerce')
    if df.isnull().any().any():
        raise ValueError("Input contains non-numeric values. XGBoost requires numeric inputs.")
    
    return df

# -------------------------------
# Prediction
# -------------------------------
def predict_fn(input_data, bundle):
    model = bundle["model"]
    threshold = bundle.get("threshold", 0.5)
    features = bundle.get("features", None)

    if features is not None:
        input_data = input_data[features]

    probs = model.predict_proba(input_data)[:, 1]
    preds = (probs >= threshold).astype(int)

    return preds

# -------------------------------
# Output processing
# -------------------------------
def output_fn(prediction, accept="text/csv"):
    """Format prediction output"""
    if accept == "text/csv":
        return "\n".join(map(str, prediction))
    elif accept == "application/json":
        return json.dumps(prediction.tolist())
    else:
        raise ValueError(f"Unsupported accept type: {accept}")
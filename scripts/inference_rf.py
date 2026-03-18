# inference_rf.py
import os
import joblib
import pandas as pd
import io
import json

# -------------------------------
# Load model
# -------------------------------
def model_fn(model_dir):
    """Load the trained RandomForest model from model_dir"""
    model_path = os.path.join(model_dir, "model.joblib")
    bundle = joblib.load(model_path)
    return bundle

# -------------------------------
# Input processing
# -------------------------------
def input_fn(request_body, content_type="text/csv"):
    """Parse CSV or JSON input into a pandas DataFrame"""
    if content_type == "text/csv":
        return pd.read_csv(io.StringIO(request_body) if isinstance(request_body, str) else request_body)
    elif content_type == "application/json":
        return pd.DataFrame(json.loads(request_body))
    else:
        raise ValueError(f"Unsupported content type: {content_type}")

# -------------------------------
# Prediction
# -------------------------------
def predict_fn(input_data, bundle):
    """Run prediction using the RandomForest model"""

    model = bundle["model"]
    threshold = bundle["threshold"]

    probs = model.predict_proba(input_data)[:, 1]
    preds = (probs >= threshold).astype(int)

    return preds

# -------------------------------
# Output processing
# -------------------------------
def output_fn(prediction, accept="text/csv"):
    """Format prediction output"""
    if accept == "text/csv":
        out = io.StringIO()
        pd.DataFrame(prediction).to_csv(out, header=False, index=False)
        return out.getvalue()
    elif accept == "application/json":
        return json.dumps(prediction.tolist())
    else:
        raise ValueError(f"Unsupported accept type: {accept}")
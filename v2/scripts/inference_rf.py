"""
inference_rf.py
---------------
SageMaker inference script for the Random Forest churn model.

Matches model_train_rf.py which saves model.joblib as a DICT:
    {
        "model"     : <RandomForestClassifier>,
        "features"  : [col1, col2, ...],   <- column order for input data
        "threshold" : float                <- tuned decision threshold
    }

SageMaker serving hooks
------------------------
  model_fn    - load the bundle from disk
  input_fn    - deserialise the raw HTTP request body
  predict_fn  - run inference using the tuned threshold
  output_fn   - serialise predictions back to the caller

Supported content types:  text/csv  |  application/json
"""

import os
import io
import json
import joblib
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. Model loading
# ---------------------------------------------------------------------------

def model_fn(model_dir: str):
    """
    Load the dict bundle saved by model_train_rf.py:
        {"model": estimator, "features": [...], "threshold": float}
    """
    model_path = os.path.join(model_dir, "model.joblib")
    bundle = joblib.load(model_path)
    print(f"[inference_rf] Bundle loaded from : {model_path}")
    print(f"[inference_rf] Features           : {bundle['features']}")
    print(f"[inference_rf] Threshold          : {bundle.get('threshold', 0.5)}")
    return bundle


# ---------------------------------------------------------------------------
# 2. Input deserialisation
# ---------------------------------------------------------------------------

def input_fn(request_body, content_type: str = "text/csv"):
    """
    Convert the raw HTTP request body into a pandas DataFrame.

    text/csv         - rows without header, column order must match
                       the feature list stored in the bundle
    application/json - list of dicts [{"col": val, ...}, ...]
                       or a single dict {"col": val, ...}
    """
    if content_type == "text/csv":
        return pd.read_csv(io.StringIO(request_body), header=None)

    elif content_type == "application/json":
        payload = json.loads(request_body)
        if isinstance(payload, dict):
            payload = [payload]
        return pd.DataFrame(payload)

    else:
        raise ValueError(
            f"[inference_rf] Unsupported content type: {content_type}. "
            "Use 'text/csv' or 'application/json'."
        )


# ---------------------------------------------------------------------------
# 3. Prediction
# ---------------------------------------------------------------------------

def predict_fn(input_data: pd.DataFrame, bundle: dict):
    """
    Apply the tuned threshold from training to produce final 0/1 labels.

    If input arrives as CSV (no column names), reorder columns using the
    feature list stored in the bundle so the model receives them correctly.
    """
    model     = bundle["model"]
    features  = bundle["features"]
    threshold = bundle.get("threshold", 0.5)

    # Assign column names when input arrives without headers (text/csv)
    if list(input_data.columns) == list(range(len(input_data.columns))):
        if len(input_data.columns) == len(features):
            input_data.columns = features
        else:
            raise ValueError(
                f"[inference_rf] Expected {len(features)} columns, "
                f"got {len(input_data.columns)}."
            )

    # Ensure correct column order
    input_data = input_data[features]

    probabilities = model.predict_proba(input_data.values)[:, 1]
    predictions   = (probabilities >= threshold).astype(int)

    return {
        "predictions":  predictions.tolist(),
        "probabilities": probabilities.tolist(),
        "threshold":    threshold,
        "model_type":   "random_forest",
    }


# ---------------------------------------------------------------------------
# 4. Output serialisation
# ---------------------------------------------------------------------------

def output_fn(prediction: dict, accept: str = "application/json"):
    """
    application/json - {"predictions": [...], "probabilities": [...], ...}
    text/csv         - one line per row: <label>,<probability>
    """
    if accept == "application/json":
        return json.dumps(prediction), "application/json"

    elif accept == "text/csv":
        rows = zip(prediction["predictions"], prediction["probabilities"])
        csv_body = "\n".join(f"{int(p)},{prob:.6f}" for p, prob in rows)
        return csv_body, "text/csv"

    else:
        return json.dumps(prediction), "application/json"
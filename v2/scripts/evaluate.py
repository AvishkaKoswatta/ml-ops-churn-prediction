"""
evaluate.py
-----------
SageMaker Processing script that evaluates a trained churn model.

Called by EvaluationStepRF and EvaluationStepXGB in the pipeline.

Container mounts
----------------
/opt/ml/processing/model/      - model.tar.gz from training step
/opt/ml/processing/test/       - processed CSV files from preprocessing step
/opt/ml/processing/evaluation/ - output directory for JSON report

Matches model_train_rf.py behaviour
-------------------------------------
- Input CSV  : processed.csv  (single file, no train/test split done externally)
- model.joblib is a DICT: {"model": ..., "features": [...], "threshold": float}
- train_test_split is performed here with same seed (42) to get the held-out set
"""

import os
import json
import tarfile
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MODEL_DIR  = "/opt/ml/processing/model"
TEST_DIR   = "/opt/ml/processing/test"
OUTPUT_DIR = "/opt/ml/processing/evaluation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Extract model.tar.gz  →  model.joblib
# ---------------------------------------------------------------------------
tar_path = os.path.join(MODEL_DIR, "model.tar.gz")
with tarfile.open(tar_path, "r:gz") as tar:
    tar.extractall(MODEL_DIR)

model_path = os.path.join(MODEL_DIR, "model.joblib")

# model.joblib is saved as a dict by model_train_rf.py:
#   {"model": <estimator>, "features": [...], "threshold": float}
bundle    = joblib.load(model_path)
model     = bundle["model"]
features  = bundle["features"]
threshold = bundle.get("threshold", 0.5)

print(f"[evaluate] Model loaded from  : {model_path}")
print(f"[evaluate] Features           : {features}")
print(f"[evaluate] Decision threshold : {threshold}")

# ---------------------------------------------------------------------------
# 2. Load processed.csv — the same single file used by the training script
# ---------------------------------------------------------------------------
print(f"\n[evaluate] Files in {TEST_DIR}:")
for f in os.listdir(TEST_DIR):
    print(f"  → {f}")

data_path = os.path.join(TEST_DIR, "processed.csv")
if not os.path.exists(data_path):
    # Fallback: pick the first CSV found
    csv_files = [f for f in os.listdir(TEST_DIR) if f.endswith(".csv")]
    if not csv_files:
        raise FileNotFoundError(
            f"[evaluate] No CSV files found in {TEST_DIR}. "
            f"Files present: {os.listdir(TEST_DIR)}"
        )
    data_path = os.path.join(TEST_DIR, csv_files[0])
    print(f"[evaluate] processed.csv not found, using fallback: {csv_files[0]}")

df = pd.read_csv(data_path)
print(f"[evaluate] Loaded {data_path}  shape={df.shape}")

# ---------------------------------------------------------------------------
# 3. Reproduce the same train/test split used during training
#    (test_size=0.2, random_state=42, stratify=Churn)
# ---------------------------------------------------------------------------
target_col = "Churn"
X = df[features].values
y = df[target_col].values

_, X_test, _, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print(f"[evaluate] Test set shape : X={X_test.shape}  y={y_test.shape}")

# ---------------------------------------------------------------------------
# 4. Predict using the same threshold tuned during training
# ---------------------------------------------------------------------------
y_proba = model.predict_proba(X_test)[:, 1]
y_pred  = (y_proba >= threshold).astype(int)

print(f"[evaluate] Predictions made with threshold={threshold}")

# ---------------------------------------------------------------------------
# 5. Compute metrics
# ---------------------------------------------------------------------------
metrics = {
    "accuracy":         round(float(accuracy_score(y_test,  y_pred)),  4),
    "roc_auc":          round(float(roc_auc_score(y_test,   y_proba)), 4),
    "f1":               round(float(f1_score(y_test,         y_pred)),  4),
    "precision":        round(float(precision_score(y_test,  y_pred)),  4),
    "recall":           round(float(recall_score(y_test,     y_pred)),  4),
    "threshold_used":   round(float(threshold), 4),
    "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
}

print("[evaluate] Metrics:", json.dumps(metrics, indent=2))
print("[evaluate] Classification report:\n", classification_report(y_test, y_pred))

# ---------------------------------------------------------------------------
# 6. Write evaluation report
# ---------------------------------------------------------------------------
report = {"binary_classification_metrics": metrics}
report_path = os.path.join(OUTPUT_DIR, "evaluation.json")
with open(report_path, "w") as f:
    json.dump(report, f, indent=2)

print(f"[evaluate] Report written to {report_path}")
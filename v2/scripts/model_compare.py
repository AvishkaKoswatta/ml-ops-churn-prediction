"""
compare_models.py
-----------------
SageMaker Processing script — Step 5 in the pipeline.

Reads evaluation.json from both RF and XGB evaluation steps,
compares test_roc_auc, and writes the winner's metadata to
/opt/ml/processing/output/best_model.json so the deploy step
knows which model_data S3 path and image_uri to use.

Container mounts
----------------
/opt/ml/processing/rf/    - evaluation.json from EvaluationStepRF
/opt/ml/processing/xgb/   - evaluation.json from EvaluationStepXGB
/opt/ml/processing/output/ - best_model.json written here
"""

import os
import json
import argparse

# -----------------------------------------------------------------------
# model_data and image_uri are passed as job_arguments from the pipeline
# because pipeline properties (S3 URIs) can't be read from files at
# pipeline-definition time — they must be passed as runtime arguments.
# -----------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--rf-model-data",   type=str, required=True)
parser.add_argument("--xgb-model-data",  type=str, required=True)
parser.add_argument("--rf-image-uri",    type=str, required=True)
parser.add_argument("--xgb-image-uri",   type=str, required=True)
args = parser.parse_args()

# -----------------------------------------------------------------------
# Load both evaluation reports
# -----------------------------------------------------------------------
rf_eval_path  = "/opt/ml/processing/rf/evaluation.json"
xgb_eval_path = "/opt/ml/processing/xgb/evaluation.json"

with open(rf_eval_path) as f:
    rf_eval = json.load(f)

with open(xgb_eval_path) as f:
    xgb_eval = json.load(f)

rf_auc  = rf_eval["binary_classification_metrics"]["roc_auc"]
xgb_auc = xgb_eval["binary_classification_metrics"]["roc_auc"]

rf_f1   = rf_eval["binary_classification_metrics"]["f1"]
xgb_f1  = xgb_eval["binary_classification_metrics"]["f1"]

print(f"[compare] Random Forest  → AUC={rf_auc:.4f}  F1={rf_f1:.4f}")
print(f"[compare] XGBoost        → AUC={xgb_auc:.4f}  F1={xgb_f1:.4f}")

# -----------------------------------------------------------------------
# Pick winner by test_roc_auc  (tie → prefer XGBoost)
# -----------------------------------------------------------------------
if rf_auc > xgb_auc:
    winner        = "random_forest"
    model_data    = args.rf_model_data
    image_uri     = args.rf_image_uri
    inference_script = "inference_rf.py"
    winner_auc    = rf_auc
    winner_f1     = rf_f1
    loser         = "xgboost"
    loser_auc     = xgb_auc
else:
    winner        = "xgboost"
    model_data    = args.xgb_model_data
    image_uri     = args.xgb_image_uri
    inference_script = "inference_xgb.py"
    winner_auc    = xgb_auc
    winner_f1     = xgb_f1
    loser         = "random_forest"
    loser_auc     = rf_auc

print(f"\n[compare] ✓ Winner : {winner}")
print(f"[compare]   AUC    : {winner_auc:.4f}  (vs {loser} {loser_auc:.4f})")
print(f"[compare]   F1     : {winner_f1:.4f}")
print(f"[compare]   model_data    : {model_data}")
print(f"[compare]   inference     : {inference_script}")

# -----------------------------------------------------------------------
# Write winner metadata for the deploy step to read
# -----------------------------------------------------------------------
output_dir = "/opt/ml/processing/output"
os.makedirs(output_dir, exist_ok=True)

best_model = {
    "winner":           winner,
    "model_data":       model_data,
    "image_uri":        image_uri,
    "inference_script": inference_script,
    "auc":              winner_auc,
    "f1":               winner_f1,
    "rf_auc":           rf_auc,
    "xgb_auc":          xgb_auc,
}

output_path = os.path.join(output_dir, "best_model.json")
with open(output_path, "w") as f:
    json.dump(best_model, f, indent=2)

print(f"\n[compare] best_model.json written to {output_path}")
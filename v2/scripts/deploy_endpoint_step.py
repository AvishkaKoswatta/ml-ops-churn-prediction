"""
deploy_endpoint_step.py
-----------------------
Reads best_model.json, locates the sourcedir.tar.gz that SageMaker
created during training (contains inference_rf.py / inference_xgb.py),
then creates Model → EndpointConfig → Endpoint in sequence.

Why sourcedir.tar.gz matters
------------------------------
When SKLearn/XGBoost estimators are used with source_dir="../scripts",
SageMaker packages all scripts into a SEPARATE sourcedir.tar.gz and
stores its S3 URI in the training job metadata under
  CodeS3Location  (SKLearn)  or
  HyperParameters["sagemaker_submit_directory"]  (XGBoost)

The serving container reads SAGEMAKER_SUBMIT_DIRECTORY to find
inference_rf.py / inference_xgb.py. If this env var is missing or
wrong the container never finds the script → health check fails after
~25 minutes.

This script looks up the correct S3 URI from the training job that
produced the model artifact and sets it explicitly.
"""

import argparse
import boto3
import json
import os
import re
import time

parser = argparse.ArgumentParser()
parser.add_argument("--endpoint-name",  type=str, required=True)
parser.add_argument("--role-arn",       type=str, required=True)
parser.add_argument("--instance-type",  type=str, default="ml.t2.medium")
parser.add_argument("--instance-count", type=int, default=1)
args = parser.parse_args()

# -----------------------------------------------------------------------
# Read winner metadata written by compare_models.py
# -----------------------------------------------------------------------
best_model_path = "/opt/ml/processing/best/best_model.json"
with open(best_model_path) as f:
    best = json.load(f)

winner           = best["winner"]
model_data       = best["model_data"]      # s3://.../model.tar.gz
image_uri        = best["image_uri"]
inference_script = best["inference_script"]
winner_auc       = best["auc"]

print(f"[deploy] ===== Deploying best model =====")
print(f"[deploy] winner           : {winner}")
print(f"[deploy] AUC              : {winner_auc:.4f}")
print(f"[deploy] model_data       : {model_data}")
print(f"[deploy] inference_script : {inference_script}")
print(f"[deploy] endpoint-name    : {args.endpoint_name}")
print(f"[deploy] instance-type    : {args.instance_type}")
print(f"[deploy] instance-count   : {args.instance_count}")

# -----------------------------------------------------------------------
# Locate the training job name from the model_data S3 path
#
# model_data looks like:
#   s3://<bucket>/model-artifacts/<training-job-name>/output/model.tar.gz
# -----------------------------------------------------------------------
region = os.environ.get("AWS_DEFAULT_REGION", "ap-south-1")
sm     = boto3.client("sagemaker", region_name=region)

# Extract training job name from the S3 path
# path pattern: .../model-artifacts/<job-name>/output/model.tar.gz
match = re.search(r"model-artifacts/([^/]+)/output/model\.tar\.gz", model_data)
if not match:
    raise ValueError(f"[deploy] Cannot parse training job name from: {model_data}")

training_job_name = match.group(1)
print(f"\n[deploy] Training job name: {training_job_name}")

# -----------------------------------------------------------------------
# Look up sourcedir.tar.gz S3 URI from the training job
#
# For SKLearn: stored in Environment["SAGEMAKER_SUBMIT_DIRECTORY"]
#              on the training container (captured in job description)
# For XGBoost: stored in HyperParameters["sagemaker_submit_directory"]
# -----------------------------------------------------------------------
job_desc     = sm.describe_training_job(TrainingJobName=training_job_name)
hyperparams  = job_desc.get("HyperParameters", {})
env          = job_desc.get("Environment", {})
container    = job_desc.get("AlgorithmSpecification", {})

print(f"[deploy] HyperParameters keys : {list(hyperparams.keys())}")
print(f"[deploy] Environment keys     : {list(env.keys())}")

sourcedir_uri = None

# XGBoost stores it in hyperparameters (JSON-encoded string with quotes)
raw = hyperparams.get("sagemaker_submit_directory", "")
if raw:
    sourcedir_uri = raw.strip('"').strip("'")
    print(f"[deploy] sourcedir from HyperParameters: {sourcedir_uri}")

# SKLearn stores it in Environment
if not sourcedir_uri:
    sourcedir_uri = env.get("SAGEMAKER_SUBMIT_DIRECTORY", "")
    if sourcedir_uri:
        print(f"[deploy] sourcedir from Environment: {sourcedir_uri}")

if not sourcedir_uri:
    print("[deploy] WARNING: sourcedir not found in job metadata.")
    print("[deploy] Attempting to infer from model_data path ...")
    # Fallback: sourcedir.tar.gz sits next to model.tar.gz in S3
    sourcedir_uri = model_data.replace(
        "/output/model.tar.gz", "/output/sourcedir.tar.gz"
    )
    print(f"[deploy] Inferred sourcedir: {sourcedir_uri}")

print(f"\n[deploy] SAGEMAKER_SUBMIT_DIRECTORY = {sourcedir_uri}")

# -----------------------------------------------------------------------
# Create SageMaker Model
# Both SAGEMAKER_PROGRAM and SAGEMAKER_SUBMIT_DIRECTORY must be set so
# the serving container knows which script to run and where to find it.
# -----------------------------------------------------------------------
timestamp  = int(time.time())
model_name = f"{args.endpoint_name}-{winner.replace('_', '-')}-{timestamp}"
print(f"\n[deploy] Creating model: {model_name}")

sm.create_model(
    ModelName=model_name,
    ExecutionRoleArn=args.role_arn,
    PrimaryContainer={
        "Image":        image_uri,
        "ModelDataUrl": model_data,
        "Environment": {
            "SAGEMAKER_PROGRAM":          inference_script,
            "SAGEMAKER_SUBMIT_DIRECTORY": sourcedir_uri,
        },
    },
)
print(f"[deploy] Model created: {model_name}")

# -----------------------------------------------------------------------
# Create EndpointConfig
# -----------------------------------------------------------------------
config_name = f"{args.endpoint_name}-config-{timestamp}"
print(f"[deploy] Creating endpoint config: {config_name}")

sm.create_endpoint_config(
    EndpointConfigName=config_name,
    ProductionVariants=[
        {
            "VariantName":          "AllTraffic",
            "ModelName":            model_name,
            "InitialInstanceCount": args.instance_count,
            "InstanceType":         args.instance_type,
            "InitialVariantWeight": 1.0,
        }
    ],
)
print(f"[deploy] Endpoint config created: {config_name}")

# -----------------------------------------------------------------------
# Create or update endpoint
# -----------------------------------------------------------------------
try:
    sm.describe_endpoint(EndpointName=args.endpoint_name)
    print(f"[deploy] Endpoint exists — updating: {args.endpoint_name}")
    sm.update_endpoint(
        EndpointName=args.endpoint_name,
        EndpointConfigName=config_name,
    )
except sm.exceptions.ClientError as e:
    if "Could not find endpoint" in str(e):
        print(f"[deploy] Creating new endpoint: {args.endpoint_name}")
        sm.create_endpoint(
            EndpointName=args.endpoint_name,
            EndpointConfigName=config_name,
        )
    else:
        raise

# -----------------------------------------------------------------------
# Wait for InService
# -----------------------------------------------------------------------
print(f"\n[deploy] Waiting for endpoint to become InService ...")
while True:
    response = sm.describe_endpoint(EndpointName=args.endpoint_name)
    status   = response["EndpointStatus"]
    print(f"[deploy] Status: {status}")

    if status == "InService":
        print(f"\n[deploy] ✓ Endpoint InService : {args.endpoint_name}")
        print(f"[deploy] ✓ Serving model      : {winner}  (AUC={winner_auc:.4f})")
        break
    elif status in ("Failed", "OutOfService", "RollingBack"):
        raise RuntimeError(
            f"[deploy] Endpoint failed. "
            f"Reason: {response.get('FailureReason', 'unknown')}. "
            f"Check CloudWatch: /aws/sagemaker/Endpoints/{args.endpoint_name}"
        )

    time.sleep(30)
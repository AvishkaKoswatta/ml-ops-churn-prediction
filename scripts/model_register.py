# scripts/register_model.py

import boto3
import argparse

# -------------------------------
# Parse arguments from pipeline
# -------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--MODEL_NAME", type=str, required=True)
parser.add_argument("--MODEL_DATA", type=str, required=True)
parser.add_argument("--CONTAINER_IMAGE", type=str, required=True)

args = parser.parse_args()

# -------------------------------
# SageMaker client
# -------------------------------
sm_client = boto3.client("sagemaker")

# -------------------------------
# Create model package in Model Registry
# -------------------------------
response = sm_client.create_model_package(
    ModelPackageName=args.MODEL_NAME,
    ModelApprovalStatus="PendingManualApproval",
    InferenceSpecification={
        "Containers": [
            {
                "Image": args.CONTAINER_IMAGE,
                "ModelDataUrl": args.MODEL_DATA
            }
        ],
        "SupportedContentTypes": ["text/csv"],
        "SupportedResponseMIMETypes": ["text/csv"]
    }
)

print(f"Model package created: {response['ModelPackageArn']}")
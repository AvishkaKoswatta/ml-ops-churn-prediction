import boto3
import os

def lambda_handler(event, context):
    sm_client = boto3.client("sagemaker")

    # Get model artifact path from the pipeline step input
    model_s3_path = event["model_s3_path"]

    # Create a model package in Model Registry
    response = sm_client.create_model_package(
        ModelPackageName="ChurnModel-" + context.aws_request_id,  # unique name
        ModelApprovalStatus="PendingManualApproval",
        InferenceSpecification={
            "Containers": [
                {
                    "Image": "683313688378.dkr.ecr.ap-south-1.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py39",
                    "ModelDataUrl": model_s3_path
                }
            ],
            "SupportedContentTypes": ["text/csv"],
            "SupportedResponseMIMETypes": ["text/csv"]
        }
    )

    print("Model package created:", response["ModelPackageArn"])
    return {"ModelPackageArn": response["ModelPackageArn"]}
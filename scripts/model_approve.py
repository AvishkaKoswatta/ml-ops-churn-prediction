# approve_model.py
import boto3
from config import MODEL_PACKAGE_ARN, REGION

sm = boto3.client("sagemaker", region_name=REGION)

response = sm.update_model_package(
    ModelPackageArn=MODEL_PACKAGE_ARN,
    ModelApprovalStatus="Approved"
)

print("Model approved:", response)
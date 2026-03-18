# run this once in a python shell or notebook
import boto3
sm = boto3.client("sagemaker", region_name="ap-south-1")

try:
    sm.create_model_package_group(
        ModelPackageGroupName="ChurnModelPackageGroup",
        ModelPackageGroupDescription="Churn prediction models (RF + XGB)"
    )
    print("Created")
except sm.exceptions.ResourceInUse:
    print("Already exists, skipping")
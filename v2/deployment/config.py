"""
config.py
---------
Shared configuration for the canary deployment script (deploy_endpoint.py).
Edit the values here and all other scripts pick them up automatically.
"""

# AWS region
REGION = "ap-south-1"

# IAM execution role ARN
EXEC_ROLE_ARN = (
    "arn:aws:iam::773145709354:role/service-role/"
    "AmazonSageMaker-ExecutionRole-20260315T122851"
)

# Model Registry group name
MODEL_PACKAGE_GROUP_NAME = "ChurnModelPackageGroup"

# -----------------------------------------------------------------------
# Endpoint names – one per model type.
# Pass the correct name when calling deploy_endpoint.py.
# -----------------------------------------------------------------------
RF_ENDPOINT_NAME  = "churn-rf-endpoint"
XGB_ENDPOINT_NAME = "churn-xgb-endpoint"

# Default endpoint targeted by deploy_endpoint.py when run directly.
# Switch to XGB_ENDPOINT_NAME when deploying the XGBoost model.
ENDPOINT_NAME = RF_ENDPOINT_NAME

# -----------------------------------------------------------------------
# Instance settings
# -----------------------------------------------------------------------
INSTANCE_TYPE           = "ml.t2.medium"
INITIAL_INSTANCE_COUNT  = 1
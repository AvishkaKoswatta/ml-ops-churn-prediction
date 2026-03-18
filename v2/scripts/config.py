# config.py
REGION = "ap-south-1"
MODEL_PACKAGE_ARN = "arn:aws:sagemaker:ap-south-1:773145709354:model-package/ChurnModelPackageGroup/4"
ENDPOINT_NAME = "ChurnProdEndpoint"
EXEC_ROLE_ARN = "arn:aws:iam::773145709354:role/service-role/AmazonSageMaker-ExecutionRole-20260315T122851"
INSTANCE_TYPE = "ml.t2.medium"
INITIAL_INSTANCE_COUNT = 1
MODEL_PACKAGE_GROUP_NAME = "ChurnModelPackageGroup"
import json
import boto3

sagemaker_client = boto3.client('sagemaker')

def lambda_handler(event, context):
    # Extract model package ARN from the event
    model_package_arn = event['ModelPackageArn']  
    
    # Create a SageMaker Model
    model_name = "my-canary-model"
    primary_container = {
        'Image': '683313688378.dkr.ecr.ap-south-1.amazonaws.com/sagemaker-xgboost:latest',
        'ModelDataUrl': model_package_arn
    }

    response = sagemaker_client.create_model(
        ModelName=model_name,
        PrimaryContainer=primary_container,
        ExecutionRoleArn='arn:aws:iam::123456789012:role/SageMakerExecutionRole'
    )

    print("Model Created:", response)

    # Endpoint configuration for canary deployment
    endpoint_config_name = "my-canary-endpoint-config"
    response = sagemaker_client.create_endpoint_config(
        EndpointConfigName=endpoint_config_name,
        ProductionVariants=[
            {
                'VariantName': 'Canary',
                'ModelName': model_name,
                'InitialInstanceCount': 1,
                'InstanceType': 'ml.m5.large',
                'InitialVariantWeight': 0.1  # 10% traffic
            },
            {
                'VariantName': 'Primary',
                'ModelName': model_name,
                'InitialInstanceCount': 2,
                'InstanceType': 'ml.m5.large',
                'InitialVariantWeight': 0.9  # 90% traffic
            }
        ]
    )

    print("Endpoint Config Created:", response)

    # Create/Update Endpoint
    endpoint_name = "my-canary-endpoint"
    try:
        sagemaker_client.describe_endpoint(EndpointName=endpoint_name)
        response = sagemaker_client.update_endpoint(
            EndpointName=endpoint_name,
            EndpointConfigName=endpoint_config_name
        )
        print("Endpoint Updated:", response)
    except sagemaker_client.exceptions.ClientError:
        response = sagemaker_client.create_endpoint(
            EndpointName=endpoint_name,
            EndpointConfigName=endpoint_config_name
        )
        print("Endpoint Created:", response)

    return {"statusCode": 200, "body": json.dumps("Deployment triggered")}
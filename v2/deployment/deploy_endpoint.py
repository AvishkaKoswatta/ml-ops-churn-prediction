import boto3
import time
from config import MODEL_PACKAGE_GROUP_NAME, REGION, ENDPOINT_NAME, EXEC_ROLE_ARN, INSTANCE_TYPE, INITIAL_INSTANCE_COUNT

# -------------------------
# CONFIGURATION
# -------------------------
sm = boto3.client("sagemaker", region_name=REGION)
pa = boto3.client("application-autoscaling", region_name=REGION)

AUTO_SCALE_MIN = 1
AUTO_SCALE_MAX = 5
TARGET_INVOCATIONS_PER_INSTANCE = 50.0

CANARY_INITIAL_WEIGHT = 0.05  # 5% traffic to new model initially
CANARY_INCREMENT = 0.2        # increase traffic by 20% per step
CANARY_WAIT = 60              # seconds between traffic shifts

# -------------------------
# Step 0: Find latest approved model package
# -------------------------
print("[Step 0] Finding latest approved model package ...")
response = sm.list_model_packages(
    ModelPackageGroupName=MODEL_PACKAGE_GROUP_NAME,
    ModelApprovalStatus="Approved",
    SortBy="CreationTime",
    SortOrder="Descending",
    MaxResults=1
)

if not response["ModelPackageSummaryList"]:
    raise RuntimeError("No approved model package found!")

latest_model_pkg = response["ModelPackageSummaryList"][0]
MODEL_PACKAGE_ARN = latest_model_pkg["ModelPackageArn"]
print(f"Latest approved model package: {MODEL_PACKAGE_ARN}")

# -------------------------
# Step 1: Create new SageMaker model
# -------------------------
timestamp = int(time.time())
new_model_name = f"{ENDPOINT_NAME}-model-{timestamp}"

print(f"[Step 1] Creating new model: {new_model_name} ...")
sm.create_model(
    ModelName=new_model_name,
    ExecutionRoleArn=EXEC_ROLE_ARN,
    Containers=[{"ModelPackageName": MODEL_PACKAGE_ARN}]
)
print(f"Model created: {new_model_name}")

# -------------------------
# Step 2: Check if endpoint exists
# -------------------------
try:
    current_endpoint = sm.describe_endpoint(EndpointName=ENDPOINT_NAME)
    endpoint_exists = True
except sm.exceptions.ClientError as e:
    if "Could not find endpoint" in str(e):
        endpoint_exists = False
    else:
        raise e

# -------------------------
# Step 3: Deploy endpoint or start canary
# -------------------------
if not endpoint_exists:
    # First deployment - no canary
    print(f"Endpoint {ENDPOINT_NAME} does not exist. Creating initial endpoint ...")
    endpoint_config_name = f"{ENDPOINT_NAME}-config-{timestamp}"
    sm.create_endpoint_config(
        EndpointConfigName=endpoint_config_name,
        ProductionVariants=[{
            "VariantName": "AllTraffic",
            "ModelName": new_model_name,
            "InitialInstanceCount": INITIAL_INSTANCE_COUNT,
            "InstanceType": INSTANCE_TYPE,
            "InitialVariantWeight": 1.0
        }]
    )
    sm.create_endpoint(
        EndpointName=ENDPOINT_NAME,
        EndpointConfigName=endpoint_config_name
    )
    print(f"Endpoint creation started ...")
    # Wait until endpoint is in service
    while True:
        status = sm.describe_endpoint(EndpointName=ENDPOINT_NAME)["EndpointStatus"]
        print("Current status:", status)
        if status == "InService":
            break
        elif status == "Failed":
            raise RuntimeError("Endpoint creation failed")
        time.sleep(30)
    print("Endpoint is InService with initial model")

else:
    # Endpoint exists → canary deployment
    print(f"Endpoint {ENDPOINT_NAME} exists. Starting canary deployment ...")
    current_config_name = current_endpoint["EndpointConfigName"]
    current_config = sm.describe_endpoint_config(EndpointConfigName=current_config_name)

    # Keep old variant, add new variant
    old_variant = current_config["ProductionVariants"][0]
    new_variant = {
        "VariantName": "NewModel",
        "ModelName": new_model_name,
        "InitialInstanceCount": INITIAL_INSTANCE_COUNT,
        "InstanceType": INSTANCE_TYPE,
        "InitialVariantWeight": CANARY_INITIAL_WEIGHT
    }

    # Adjust old variant weight for initial canary
    old_variant["InitialVariantWeight"] = 1.0 - CANARY_INITIAL_WEIGHT
    new_config_name = f"{ENDPOINT_NAME}-config-{timestamp}"
    sm.create_endpoint_config(
        EndpointConfigName=new_config_name,
        ProductionVariants=[old_variant, new_variant]
    )

    sm.update_endpoint(
        EndpointName=ENDPOINT_NAME,
        EndpointConfigName=new_config_name
    )
    print("Canary deployment started ...")

    # Wait until endpoint is in service
    while True:
        status = sm.describe_endpoint(EndpointName=ENDPOINT_NAME)["EndpointStatus"]
        print("Current status:", status)
        if status == "InService":
            break
        elif status == "Failed":
            raise RuntimeError("Endpoint update failed")
        time.sleep(30)

    # -------------------------
    # Step 4: Gradually shift traffic to new model
    # -------------------------
    current_weight = CANARY_INITIAL_WEIGHT
    while current_weight < 1.0:
        current_weight = min(current_weight + CANARY_INCREMENT, 1.0)
        sm.update_endpoint_weights_and_capacities(
            EndpointName=ENDPOINT_NAME,
            DesiredWeightsAndCapacities=[
                {"VariantName": old_variant["VariantName"], "DesiredWeight": 1.0 - current_weight},
                {"VariantName": new_variant["VariantName"], "DesiredWeight": current_weight}
            ]
        )
        print(f"Shifted {current_weight*100:.0f}% traffic to NewModel")
        time.sleep(CANARY_WAIT)

    print("Canary deployment complete: 100% traffic to NewModel")

# -------------------------
# Step 5: Attach Auto-Scaling (per variant)
# -------------------------
variants_to_scale = []
if not endpoint_exists:
    variants_to_scale = [{"VariantName": "AllTraffic"}]
else:
    variants_to_scale = [old_variant, new_variant]

for variant in variants_to_scale:
    resource_id = f"endpoint/{ENDPOINT_NAME}/variant/{variant['VariantName']}"
    pa.register_scalable_target(
        ServiceNamespace="sagemaker",
        ResourceId=resource_id,
        ScalableDimension="sagemaker:variant:DesiredInstanceCount",
        MinCapacity=AUTO_SCALE_MIN,
        MaxCapacity=AUTO_SCALE_MAX
    )
    pa.put_scaling_policy(
        PolicyName=f"{variant['VariantName']}-cpu-policy",
        ServiceNamespace="sagemaker",
        ResourceId=resource_id,
        ScalableDimension="sagemaker:variant:DesiredInstanceCount",
        PolicyType="TargetTrackingScaling",
        TargetTrackingScalingPolicyConfiguration={
            "TargetValue": TARGET_INVOCATIONS_PER_INSTANCE,
            "PredefinedMetricSpecification": {"PredefinedMetricType": "SageMakerVariantInvocationsPerInstance"},
            "ScaleOutCooldown": 60,
            "ScaleInCooldown": 300
        }
    )

print("Auto-scaling attached to all variants")


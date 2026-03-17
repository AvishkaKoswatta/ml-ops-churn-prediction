# import sagemaker
# from sagemaker.sklearn.processing import SKLearnProcessor
# from sagemaker.sklearn.estimator import SKLearn
# from sagemaker.processing import ProcessingInput, ProcessingOutput, ScriptProcessor
# from sagemaker.workflow.pipeline import Pipeline
# from sagemaker.workflow.steps import ProcessingStep, TrainingStep
# from sagemaker.xgboost.estimator import XGBoost



# # -------------------------------
# # AWS & SageMaker setup
# # -------------------------------
# role = "arn:aws:iam::773145709354:role/service-role/AmazonSageMaker-ExecutionRole-20260315T122851"
# sess = sagemaker.Session()

# # -------------------------------
# # Step 1: Preprocessing
# # -------------------------------
# processor = SKLearnProcessor(
#     framework_version="1.2-1",
#     role=role,
#     instance_type="ml.t3.medium",
#     instance_count=1,
#     base_job_name="churn-preprocess"
# )

# preprocessing_step = ProcessingStep(
#     name="PreprocessingStep",
#     processor=processor,
#     code="../scripts/preprocess.py",
#     inputs=[
#         ProcessingInput(
#             source="s3://customer-churn-prediction-aws-project/raw/Telco-Customer-Churn.csv",
#             destination="/opt/ml/processing/input"
#         )
#     ],
#     outputs=[
#         ProcessingOutput(
#             source="/opt/ml/processing/output",
#             destination="s3://customer-churn-prediction-aws-project/processed/",
#             output_name="processed_data"
#         )
#     ]
# )

# # -------------------------------
# # Step 2a: RandomForest Training
# # -------------------------------
# rf_estimator = SKLearn(
#     entry_point="model_train_rf.py",
#     source_dir="../scripts",
#     role=role,
#     instance_type="ml.m5.large",
#     instance_count=1,
#     framework_version="1.2-1",
#     py_version="py3",
#     output_path="s3://customer-churn-prediction-aws-project/model-artifacts",
#     base_job_name="rf-churn"
# )

# training_step_rf = TrainingStep(
#     name="TrainingStepRF",
#     estimator=rf_estimator,
#     inputs={
#         "train": preprocessing_step.properties.ProcessingOutputConfig.Outputs["processed_data"].S3Output.S3Uri
#     }
# )

# # -------------------------------
# # Step 2b: XGBoost Training
# # -------------------------------

# xgb_estimator = XGBoost(
#     entry_point="model_train_xgb.py",
#     source_dir="../scripts",
#     role=role,
#     instance_type="ml.m5.large",
#     instance_count=1,
#     framework_version="1.2-1",   
#     py_version="py3",
#     output_path="s3://customer-churn-prediction-aws-project/model-artifacts",
#     base_job_name="xgb-churn"
# )

# training_step_xgb = TrainingStep(
#     name="TrainingStepXGB",
#     estimator=xgb_estimator,
#     inputs={
#         "train": preprocessing_step.properties.ProcessingOutputConfig.Outputs["processed_data"].S3Output.S3Uri
#     }
# )

# def create_registration_step(model_step: TrainingStep, name: str, container_image: str) -> ProcessingStep:
#     return ProcessingStep(
#         name=name,
#         processor=ScriptProcessor(
#             image_uri="683313688378.dkr.ecr.ap-south-1.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py39",
#             command=["python3"],
#             instance_type="ml.m5.large",
#             instance_count=1,
#             role=role,
#             base_job_name=f"{name}-register"
#         ),
#         code="../scripts/model_register.py",
#         job_arguments=[
#             f"--MODEL_NAME=ChurnModel-{name}",
#             "--MODEL_DATA", model_step.properties.ModelArtifacts.S3ModelArtifacts.to_string(),
#             "--CONTAINER_IMAGE", container_image
#         ]
#     )

# register_rf_step = create_registration_step(
#     model_step=training_step_rf,
#     name="RegisterRFModel",
#     container_image="683313688378.dkr.ecr.ap-south-1.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py39"
# )

# register_xgb_step = create_registration_step(
#     model_step=training_step_xgb,
#     name="RegisterXGBModel",
#     container_image="683313688378.dkr.ecr.ap-south-1.amazonaws.com/sagemaker-xgboost:1.7-1"
# )

# # -------------------------------
# # Step 4: Create pipeline
# # -------------------------------
# pipeline = Pipeline(
#     name="ChurnPredictionPipelineLocalScripts",
#     steps=[
#         preprocessing_step,
#         training_step_rf,
#         training_step_xgb,
#         register_rf_step,
#         register_xgb_step
#     ],
#     sagemaker_session=sess
# )

# # Upload pipeline to SageMaker
# pipeline.upsert(role_arn=role)

# # Start the pipeline
# execution = pipeline.start()
# print(f"Pipeline started with ARN: {execution.arn}")

# # Wait for pipeline to finish
# print("Waiting for pipeline to complete...")
# execution.wait()  # <--- This ensures all steps finish

# # Now describe execution
# execution_info = execution.describe()
# status = execution_info['PipelineExecutionStatus']
# print(f"Pipeline Execution Status: {status}")
# print("-" * 80)

# # Print step-level details
# for step in execution_info.get('PipelineExecutionSteps', []):
#     step_name = step.get('StepName', 'N/A')
#     step_status = step.get('StepStatus', 'N/A')
#     start_time = step.get('StartTime', 'N/A')
#     end_time = step.get('EndTime', 'N/A')
#     failure_reason = step.get('FailureReason', '')

#     print(f"Step Name      : {step_name}")
#     print(f"Step Status    : {step_status}")
#     print(f"Start Time     : {start_time}")
#     print(f"End Time       : {end_time}")
#     if failure_reason:
#         print(f"Failure Reason : {failure_reason}")
#     print("-" * 80)








import sagemaker
import boto3
from sagemaker import image_uris
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep, TrainingStep
from sagemaker.xgboost.estimator import XGBoost
from sagemaker.workflow.model_step import ModelStep
from sagemaker.model import Model
from sagemaker.workflow.step_collections import RegisterModel

# -------------------------------
# AWS & SageMaker setup
# -------------------------------
role = "arn:aws:iam::773145709354:role/service-role/AmazonSageMaker-ExecutionRole-20260315T122851"
sess = sagemaker.Session()
region = sess.boto_region_name

# -------------------------------
# Create Model Package Group (run once safely)
# -------------------------------
# sm_client = boto3.client("sagemaker")

# model_package_group_name = "ChurnModelPackageGroup"

# try:
#     sm_client.create_model_package_group(
#         ModelPackageGroupName=model_package_group_name,
#         ModelPackageGroupDescription="Churn prediction models (RF + XGB)"
#     )
#     print("Model Package Group created")
# except sm_client.exceptions.ResourceInUse:
#     print("Model Package Group already exists")

model_package_group_name = "ChurnModelPackageGroup"

# -------------------------------
# Step 1: Preprocessing
# -------------------------------
processor = SKLearnProcessor(
    framework_version="1.2-1",
    role=role,
    instance_type="ml.t3.medium",
    instance_count=1,
    base_job_name="churn-preprocess"
)

preprocessing_step = ProcessingStep(
    name="PreprocessingStep",
    processor=processor,
    code="../scripts/preprocess.py",
    inputs=[
        ProcessingInput(
            source="s3://customer-churn-prediction-aws-project/raw/Telco-Customer-Churn.csv",
            destination="/opt/ml/processing/input"
        )
    ],
    outputs=[
        ProcessingOutput(
            source="/opt/ml/processing/output",
            destination="s3://customer-churn-prediction-aws-project/processed/",
            output_name="processed_data"
        )
    ]
)

# -------------------------------
# Step 2a: RandomForest Training
# -------------------------------
rf_estimator = SKLearn(
    entry_point="model_train_rf.py",
    source_dir="../scripts",
    role=role,
    instance_type="ml.m5.large",
    instance_count=1,
    framework_version="1.2-1",
    py_version="py3",
    output_path="s3://customer-churn-prediction-aws-project/model-artifacts",
    base_job_name="rf-churn"
)

training_step_rf = TrainingStep(
    name="TrainingStepRF",
    estimator=rf_estimator,
    inputs={
        "train": preprocessing_step.properties.ProcessingOutputConfig.Outputs["processed_data"].S3Output.S3Uri
    }
)

# -------------------------------
# Step 2b: XGBoost Training
# -------------------------------
xgb_estimator = XGBoost(
    entry_point="model_train_xgb.py",
    source_dir="../scripts",
    role=role,
    instance_type="ml.m5.large",
    instance_count=1,
    framework_version="1.7-1",
    py_version="py3",
    output_path="s3://customer-churn-prediction-aws-project/model-artifacts",
    base_job_name="xgb-churn"
)

training_step_xgb = TrainingStep(
    name="TrainingStepXGB",
    estimator=xgb_estimator,
    inputs={
        "train": preprocessing_step.properties.ProcessingOutputConfig.Outputs["processed_data"].S3Output.S3Uri
    }
)

# -------------------------------
# Step 3: Create Model objects
# -------------------------------
rf_model = Model(
    image_uri=image_uris.retrieve(
        framework="sklearn",
        region=region,
        version="1.2-1"
    ),
    model_data=training_step_rf.properties.ModelArtifacts.S3ModelArtifacts,
    role=role,
    sagemaker_session=sess
)

xgb_model = Model(
    image_uri=image_uris.retrieve(
        framework="xgboost",
        region=region,
        version="1.7-1"
    ),
    model_data=training_step_xgb.properties.ModelArtifacts.S3ModelArtifacts,
    role=role,
    sagemaker_session=sess
)

# -------------------------------
# Step 4: Register Models
# -------------------------------
register_rf_step = RegisterModel(
    name="RegisterRFModel",
    estimator=rf_estimator,
    model_data=training_step_rf.properties.ModelArtifacts.S3ModelArtifacts,
    content_types=["text/csv"],
    response_types=["text/csv"],
    inference_instances=["ml.t2.medium"],
    transform_instances=["ml.m5.large"],
    model_package_group_name=model_package_group_name,
    approval_status="PendingManualApproval"
)

register_xgb_step = RegisterModel(
    name="RegisterXGBModel",
    estimator=xgb_estimator,
    model_data=training_step_xgb.properties.ModelArtifacts.S3ModelArtifacts,
    content_types=["text/csv"],
    response_types=["text/csv"],
    inference_instances=["ml.t2.medium"],
    transform_instances=["ml.m5.large"],
    model_package_group_name=model_package_group_name,
    approval_status="PendingManualApproval"
)

# -------------------------------
# Step 6: Create Pipeline
# -------------------------------
pipeline = Pipeline(
    name="ChurnPredictionPipelineLocalScripts",
    steps=[
        preprocessing_step,
        training_step_rf,
        training_step_xgb,
        register_rf_step,
        register_xgb_step
    ],
    sagemaker_session=sess
)

# -------------------------------
# Execute Pipeline
# -------------------------------
pipeline.upsert(role_arn=role)

execution = pipeline.start()
print(f"Pipeline started with ARN: {execution.arn}")

print("Waiting for pipeline to complete...")
execution.wait()

# -------------------------------
# Check Execution Status
# -------------------------------
execution_info = execution.describe()
status = execution_info['PipelineExecutionStatus']

print(f"\nPipeline Execution Status: {status}")
print("-" * 80)

for step in execution_info.get('PipelineExecutionSteps', []):
    print(f"Step Name      : {step.get('StepName')}")
    print(f"Step Status    : {step.get('StepStatus')}")
    print(f"Start Time     : {step.get('StartTime')}")
    print(f"End Time       : {step.get('EndTime')}")
    
    if step.get('FailureReason'):
        print(f"Failure Reason : {step.get('FailureReason')}")
    
    print("-" * 80)
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep, TrainingStep
from sagemaker.workflow.step_collections import RegisterModel
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.xgboost.estimator import XGBoost
from sagemaker.model import Model
from sagemaker.workflow.model_step import ModelStep
from sagemaker import Session, image_uris

import sagemaker

# -------------------------------
# AWS & SageMaker setup
# -------------------------------
role = "arn:aws:iam::773145709354:role/service-role/AmazonSageMaker-ExecutionRole-20260315T122851"
sess = sagemaker.Session()
region = sess.boto_region_name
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
        sagemaker.processing.ProcessingInput(
            source="s3://customer-churn-prediction-aws-project/raw/Telco-Customer-Churn.csv",
            destination="/opt/ml/processing/input"
        )
    ],
    outputs=[
        sagemaker.processing.ProcessingOutput(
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
# Step 3: Create runtime Model objects
# -------------------------------
# Use ModelStep to wrap SKLearnModel / XGBoostModel after training completes
rf_model_step = ModelStep(
    name="RFModelStep",
    step_args=Model(
        image_uri=image_uris.retrieve("sklearn", region, version="1.2-1"),
        model_data=training_step_rf.properties.ModelArtifacts.S3ModelArtifacts,
        role=role,
        entry_point="inference_rf.py",
        sagemaker_session=sess
    ).create(instance_type="ml.m5.large")  # optional: specify instance type for testing
)

xgb_model_step = ModelStep(
    name="XGBModelStep",
    step_args=Model(
        image_uri=image_uris.retrieve("xgboost", region, version="1.7-1"),
        model_data=training_step_xgb.properties.ModelArtifacts.S3ModelArtifacts,
        role=role,
        entry_point="inference_xgb.py",
        sagemaker_session=sess
    ).create(instance_type="ml.m5.large")
)

# -------------------------------
# Step 4: Register Models
# -------------------------------
register_rf_step = RegisterModel(
    name="RegisterRFModel",
    estimator=rf_estimator,  # <--- pass the estimator, not SKLearnModel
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
    estimator=xgb_estimator,  # <--- pass the estimator, not XGBoostModel
    model_data=training_step_xgb.properties.ModelArtifacts.S3ModelArtifacts,
    content_types=["text/csv"],
    response_types=["text/csv"],
    inference_instances=["ml.t2.medium"],
    transform_instances=["ml.m5.large"],
    model_package_group_name=model_package_group_name,
    approval_status="PendingManualApproval"
)

# -------------------------------
# Step 5: Build Pipeline
# -------------------------------
pipeline = Pipeline(
    name="ChurnPredictionPipelineRuntimeModel",
    steps=[
        preprocessing_step,
        training_step_rf,
        training_step_xgb,
        rf_model_step,
        xgb_model_step,
        register_rf_step,
        register_xgb_step
    ],
    sagemaker_session=sess
)

# -------------------------------
# Step 6: Execute Pipeline
# -------------------------------
pipeline.upsert(role_arn=role)
execution = pipeline.start()
print(f"Pipeline started with ARN: {execution.arn}")
execution.wait()
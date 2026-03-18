# """
# churn_pipeline.py  (no Lambda required)
# ----------------------------------------
# All scripts run from your LOCAL scripts/ folder.
# SageMaker uploads them automatically via source_dir="../scripts".

# Pipeline stages
# ---------------
# 1.  PreprocessingStep    - cleans raw CSV                  → uses preprocess.py
# 2a. TrainingStepRF       - trains Random Forest            → uses model_train_rf.py
# 2b. TrainingStepXGB      - trains XGBoost                  → uses model_train_xgb.py
# 3a. EvaluationStepRF     - evaluates RF on test set        → uses evaluate.py
# 3b. EvaluationStepXGB    - evaluates XGB on test set       → uses evaluate.py
# 4a. RegisterRFModel      - registers RF in Model Registry
# 4b. RegisterXGBModel     - registers XGB in Model Registry
# 5a. CreateRFModelStep    - creates SageMaker Model object  → inference_rf.py as entry point
# 5b. CreateXGBModelStep   - creates SageMaker Model object  → inference_xgb.py as entry point
# 6a. DeployRFEndpoint     - deploys RF endpoint             → uses deploy_endpoint_step.py
# 6b. DeployXGBEndpoint    - deploys XGB endpoint            → uses deploy_endpoint_step.py

# How inference scripts reach the endpoint
# -----------------------------------------
# SKLearn(source_dir="../scripts") zips ALL files in scripts/ and uploads
# them to S3. They are extracted into /opt/ml/model/code/ inside the
# serving container. SAGEMAKER_PROGRAM env var picks the right entry point:

#   churn-rf-endpoint  → inference_rf.py
#   churn-xgb-endpoint → inference_xgb.py
# """

# import sagemaker
# from sagemaker import image_uris
# from sagemaker.sklearn.processing import SKLearnProcessor
# from sagemaker.sklearn.estimator import SKLearn
# from sagemaker.processing import ProcessingInput, ProcessingOutput, ScriptProcessor
# from sagemaker.workflow.pipeline import Pipeline
# from sagemaker.workflow.steps import ProcessingStep, TrainingStep
# from sagemaker.xgboost.estimator import XGBoost
# from sagemaker.workflow.model_step import ModelStep
# from sagemaker.model import Model
# from sagemaker.workflow.step_collections import RegisterModel
# from sagemaker.workflow.pipeline_context import PipelineSession
# from sagemaker.workflow.parameters import ParameterString, ParameterInteger

# # -----------------------------------------------------------------------
# # Session & role
# # -----------------------------------------------------------------------
# role = "arn:aws:iam::773145709354:role/service-role/AmazonSageMaker-ExecutionRole-20260315T122851"
# sess = PipelineSession()
# region = sess.boto_region_name

# # -----------------------------------------------------------------------
# # Pipeline parameters  (override at execution time if needed)
# # -----------------------------------------------------------------------
# processing_instance_type = ParameterString(
#     name="ProcessingInstanceType", default_value="ml.t3.medium"
# )
# training_instance_type = ParameterString(
#     name="TrainingInstanceType", default_value="ml.m5.large"
# )
# endpoint_instance_type = ParameterString(
#     name="EndpointInstanceType", default_value="ml.t2.medium"
# )
# endpoint_instance_count = ParameterInteger(
#     name="EndpointInstanceCount", default_value=1
# )

# # -----------------------------------------------------------------------
# # Constants
# # -----------------------------------------------------------------------
# model_package_group_name = "ChurnModelPackageGroup"
# rf_endpoint_name         = "churn-rf-endpoint"
# xgb_endpoint_name        = "churn-xgb-endpoint"
# s3_bucket                = "customer-churn-prediction-aws-project"
# s3_raw_data              = f"s3://{s3_bucket}/raw/Telco-Customer-Churn.csv"
# s3_processed_data        = f"s3://{s3_bucket}/processed/"
# s3_model_artifacts       = f"s3://{s3_bucket}/model-artifacts"

# # -----------------------------------------------------------------------
# # Step 1 - Preprocessing
# # -----------------------------------------------------------------------
# processor = SKLearnProcessor(
#     framework_version="1.2-1",
#     role=role,
#     instance_type=processing_instance_type,
#     instance_count=1,
#     base_job_name="churn-preprocess",
#     sagemaker_session=sess,
# )

# preprocessing_step = ProcessingStep(
#     name="PreprocessingStep",
#     processor=processor,
#     code="../scripts/preprocess.py",
#     inputs=[
#         ProcessingInput(
#             source=s3_raw_data,
#             destination="/opt/ml/processing/input",
#         )
#     ],
#     outputs=[
#         ProcessingOutput(
#             source="/opt/ml/processing/output",
#             destination=s3_processed_data,
#             output_name="processed_data",
#         )
#     ],
# )

# processed_data_uri = (
#     preprocessing_step.properties
#     .ProcessingOutputConfig.Outputs["processed_data"].S3Output.S3Uri
# )

# # -----------------------------------------------------------------------
# # Step 2a - Random Forest training
# #
# # source_dir="../scripts" packages the entire scripts/ folder into
# # model.tar.gz → so inference_rf.py is already inside when deployed.
# #
# # model_train_rf.py must save:
# #   import joblib
# #   joblib.dump(pipeline, "/opt/ml/model/model.joblib")
# # -----------------------------------------------------------------------
# rf_estimator = SKLearn(
#     entry_point="model_train_rf.py",
#     source_dir="../scripts",
#     role=role,
#     instance_type=training_instance_type,
#     instance_count=1,
#     framework_version="1.2-1",
#     py_version="py3",
#     output_path=s3_model_artifacts,
#     base_job_name="rf-churn",
#     sagemaker_session=sess,
# )

# training_step_rf = TrainingStep(
#     name="TrainingStepRF",
#     estimator=rf_estimator,
#     inputs={"train": processed_data_uri},
# )

# # -----------------------------------------------------------------------
# # Step 2b - XGBoost training
# #
# # source_dir="../scripts" also packages inference_xgb.py automatically.
# #
# # model_train_xgb.py must save:
# #   import joblib
# #   joblib.dump(pipeline, "/opt/ml/model/model.joblib")
# # -----------------------------------------------------------------------
# xgb_estimator = XGBoost(
#     entry_point="model_train_xgb.py",
#     source_dir="../scripts",
#     role=role,
#     instance_type=training_instance_type,
#     instance_count=1,
#     framework_version="1.7-1",
#     py_version="py3",
#     output_path=s3_model_artifacts,
#     base_job_name="xgb-churn",
#     sagemaker_session=sess,
# )

# training_step_xgb = TrainingStep(
#     name="TrainingStepXGB",
#     estimator=xgb_estimator,
#     inputs={"train": processed_data_uri},
# )

# # -----------------------------------------------------------------------
# # Step 3a - Evaluate Random Forest
# #
# # Uses SKLearnProcessor — RF model only needs sklearn + joblib.
# # xgboost is NOT needed here since this evaluates the RF bundle only.
# # -----------------------------------------------------------------------
# eval_processor_rf = SKLearnProcessor(
#     framework_version="1.2-1",
#     role=role,
#     instance_type=processing_instance_type,
#     instance_count=1,
#     base_job_name="churn-eval-rf",
#     sagemaker_session=sess,
# )

# evaluation_step_rf = ProcessingStep(
#     name="EvaluationStepRF",
#     processor=eval_processor_rf,
#     code="../scripts/evaluate.py",
#     inputs=[
#         ProcessingInput(
#             source=training_step_rf.properties.ModelArtifacts.S3ModelArtifacts,
#             destination="/opt/ml/processing/model",
#         ),
#         ProcessingInput(
#             source=processed_data_uri,
#             destination="/opt/ml/processing/test",
#         ),
#     ],
#     outputs=[
#         ProcessingOutput(
#             source="/opt/ml/processing/evaluation",
#             destination=f"{s3_model_artifacts}/evaluation/rf/",
#             output_name="evaluation_rf",
#         )
#     ],
#     depends_on=[training_step_rf],
# )

# # -----------------------------------------------------------------------
# # Step 3b - Evaluate XGBoost
# #
# # MUST use the XGBoost container image — NOT SKLearnProcessor.
# # joblib.load() on an XGBoost model bundle fails with
# # "ModuleNotFoundError: No module named 'xgboost'" inside the SKLearn
# # container because xgboost is not pre-installed there.
# #
# # ScriptProcessor with the official XGBoost image has both
# # xgboost + sklearn available, so evaluate.py works without changes.
# # -----------------------------------------------------------------------
# xgb_image_uri = image_uris.retrieve(
#     framework="xgboost",
#     region=region,
#     version="1.7-1",
# )

# eval_processor_xgb = ScriptProcessor(
#     image_uri=xgb_image_uri,
#     command=["python3"],
#     role=role,
#     instance_type=processing_instance_type,
#     instance_count=1,
#     base_job_name="churn-eval-xgb",
#     sagemaker_session=sess,
# )

# evaluation_step_xgb = ProcessingStep(
#     name="EvaluationStepXGB",
#     processor=eval_processor_xgb,
#     code="../scripts/evaluate.py",
#     inputs=[
#         ProcessingInput(
#             source=training_step_xgb.properties.ModelArtifacts.S3ModelArtifacts,
#             destination="/opt/ml/processing/model",
#         ),
#         ProcessingInput(
#             source=processed_data_uri,
#             destination="/opt/ml/processing/test",
#         ),
#     ],
#     outputs=[
#         ProcessingOutput(
#             source="/opt/ml/processing/evaluation",
#             destination=f"{s3_model_artifacts}/evaluation/xgb/",
#             output_name="evaluation_xgb",
#         )
#     ],
#     depends_on=[training_step_xgb],
# )

# # -----------------------------------------------------------------------
# # Step 4a - Register Random Forest
# # -----------------------------------------------------------------------
# register_rf_step = RegisterModel(
#     name="RegisterRFModel",
#     estimator=rf_estimator,
#     model_data=training_step_rf.properties.ModelArtifacts.S3ModelArtifacts,
#     content_types=["text/csv", "application/json"],
#     response_types=["application/json", "text/csv"],
#     inference_instances=["ml.t2.medium", "ml.m5.large"],
#     transform_instances=["ml.m5.large"],
#     model_package_group_name=model_package_group_name,
#     approval_status="PendingManualApproval",
#     depends_on=[evaluation_step_rf],
# )

# # -----------------------------------------------------------------------
# # Step 4b - Register XGBoost
# # -----------------------------------------------------------------------
# register_xgb_step = RegisterModel(
#     name="RegisterXGBModel",
#     estimator=xgb_estimator,
#     model_data=training_step_xgb.properties.ModelArtifacts.S3ModelArtifacts,
#     content_types=["text/csv", "application/json"],
#     response_types=["application/json", "text/csv"],
#     inference_instances=["ml.t2.medium", "ml.m5.large"],
#     transform_instances=["ml.m5.large"],
#     model_package_group_name=model_package_group_name,
#     approval_status="PendingManualApproval",
#     depends_on=[evaluation_step_xgb],
# )

# # -----------------------------------------------------------------------
# # Step 5a - Create SageMaker Model object for RF
# #
# # SAGEMAKER_PROGRAM points to inference_rf.py which is already
# # inside model.tar.gz under /opt/ml/model/code/
# # -----------------------------------------------------------------------
# rf_model = Model(
#     image_uri=image_uris.retrieve(
#         framework="sklearn",
#         region=region,
#         version="1.2-1",
#     ),
#     model_data=training_step_rf.properties.ModelArtifacts.S3ModelArtifacts,
#     role=role,
#     env={
#         "SAGEMAKER_PROGRAM":          "inference_rf.py",
#         "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
#     },
#     sagemaker_session=sess,
# )

# create_rf_model_step = ModelStep(
#     name="CreateRFModel",
#     step_args=rf_model.create(instance_type="ml.t2.medium"),
#     depends_on=[register_rf_step],
# )

# # -----------------------------------------------------------------------
# # Step 5b - Create SageMaker Model object for XGB
# # -----------------------------------------------------------------------
# xgb_model = Model(
#     image_uri=image_uris.retrieve(
#         framework="xgboost",
#         region=region,
#         version="1.7-1",
#     ),
#     model_data=training_step_xgb.properties.ModelArtifacts.S3ModelArtifacts,
#     role=role,
#     env={
#         "SAGEMAKER_PROGRAM":          "inference_xgb.py",
#         "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
#     },
#     sagemaker_session=sess,
# )

# create_xgb_model_step = ModelStep(
#     name="CreateXGBModel",
#     step_args=xgb_model.create(instance_type="ml.t2.medium"),
#     depends_on=[register_xgb_step],
# )

# # -----------------------------------------------------------------------
# # Step 6a - Deploy RF endpoint
# #
# # deploy_endpoint_step.py runs inside a Processing Job container.
# # It calls the SageMaker API to create/update the endpoint.
# # This is a plain Python script — no Lambda needed.
# # -----------------------------------------------------------------------
# deploy_rf_step = ProcessingStep(
#     name="DeployRFEndpoint",
#     processor=SKLearnProcessor(
#         framework_version="1.2-1",
#         role=role,
#         instance_type="ml.t3.medium",
#         instance_count=1,
#         base_job_name="deploy-rf",
#         sagemaker_session=sess,
#     ),
#     code="../scripts/deploy_endpoint_step.py",
#     job_arguments=[
#         "--endpoint-name",    rf_endpoint_name,
#         "--model-name",       create_rf_model_step.properties.ModelName,
#         "--instance-type",    "ml.t2.medium",
#         "--instance-count",   "1",
#     ],
#     depends_on=[create_rf_model_step],
# )

# # -----------------------------------------------------------------------
# # Step 6b - Deploy XGB endpoint
# # -----------------------------------------------------------------------
# deploy_xgb_step = ProcessingStep(
#     name="DeployXGBEndpoint",
#     processor=SKLearnProcessor(
#         framework_version="1.2-1",
#         role=role,
#         instance_type="ml.t3.medium",
#         instance_count=1,
#         base_job_name="deploy-xgb",
#         sagemaker_session=sess,
#     ),
#     code="../scripts/deploy_endpoint_step.py",
#     job_arguments=[
#         "--endpoint-name",    xgb_endpoint_name,
#         "--model-name",       create_xgb_model_step.properties.ModelName,
#         "--instance-type",    "ml.t2.medium",
#         "--instance-count",   "1",
#     ],
#     depends_on=[create_xgb_model_step],
# )

# # -----------------------------------------------------------------------
# # Assemble & run pipeline
# # -----------------------------------------------------------------------
# pipeline = Pipeline(
#     name="ChurnPredictionPipeline",
#     parameters=[
#         processing_instance_type,
#         training_instance_type,
#         endpoint_instance_type,
#         endpoint_instance_count,
#     ],
#     steps=[
#         preprocessing_step,
#         training_step_rf,
#         training_step_xgb,
#         evaluation_step_rf,
#         evaluation_step_xgb,
#         register_rf_step,
#         register_xgb_step,
#         create_rf_model_step,
#         create_xgb_model_step,
#         deploy_rf_step,
#         deploy_xgb_step,
#     ],
#     sagemaker_session=sess,
# )

# if __name__ == "__main__":
#     pipeline.upsert(role_arn=role)
#     execution = pipeline.start()
#     print(f"Pipeline started: {execution.arn}")
#     print("Waiting for completion...")
#     execution.wait()

#     info = execution.describe()
#     status = info["PipelineExecutionStatus"]
#     print(f"\nPipeline Execution Status: {status}")
#     print("-" * 80)
#     for step in info.get("PipelineExecutionSteps", []):
#         print(f"Step  : {step.get('StepName')}")
#         print(f"Status: {step.get('StepStatus')}")
#         if step.get("FailureReason"):
#             print(f"Error : {step.get('FailureReason')}")
#         print("-" * 80)


"""
churn_pipeline.py
-----------------
SageMaker Pipeline — trains RF and XGBoost, compares AUC,
deploys ONLY the best model to a single endpoint.

Pipeline stages
---------------
1.  PreprocessingStep     - cleans raw CSV               → preprocess.py
2a. TrainingStepRF        - trains Random Forest         → model_train_rf.py
2b. TrainingStepXGB       - trains XGBoost               → model_train_xgb.py
3a. EvaluationStepRF      - evaluates RF on test set     → evaluate.py
3b. EvaluationStepXGB     - evaluates XGB on test set    → evaluate.py
4a. RegisterRFModel       - registers RF in Model Registry
4b. RegisterXGBModel      - registers XGB in Model Registry
5.  ModelComparisonStep   - compares AUC, writes winner  → compare_models.py
6.  DeployBestEndpoint    - deploys winner to endpoint   → deploy_endpoint_step.py
                            → single  churn-best-endpoint

Winner selection
----------------
compare_models.py reads both evaluation.json files, compares
binary_classification_metrics.roc_auc, and writes best_model.json
with the winner's model_data S3 URI and inference script name.
deploy_endpoint_step.py reads best_model.json and deploys that model.
"""

import sagemaker
from sagemaker import image_uris
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.processing import ProcessingInput, ProcessingOutput, ScriptProcessor
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep, TrainingStep
from sagemaker.xgboost.estimator import XGBoost
from sagemaker.workflow.step_collections import RegisterModel
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.parameters import ParameterString, ParameterInteger

# -----------------------------------------------------------------------
# Session & role
# -----------------------------------------------------------------------
role = "arn:aws:iam::773145709354:role/service-role/AmazonSageMaker-ExecutionRole-20260315T122851"
sess = PipelineSession()
region = sess.boto_region_name

# -----------------------------------------------------------------------
# Pipeline parameters  (override at execution time if needed)
# -----------------------------------------------------------------------
processing_instance_type = ParameterString(
    name="ProcessingInstanceType", default_value="ml.t3.medium"
)
training_instance_type = ParameterString(
    name="TrainingInstanceType", default_value="ml.m5.large"
)
endpoint_instance_type = ParameterString(
    name="EndpointInstanceType", default_value="ml.t2.medium"
)
endpoint_instance_count = ParameterInteger(
    name="EndpointInstanceCount", default_value=1
)

# -----------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------
model_package_group_name = "ChurnModelPackageGroup"
best_endpoint_name       = "churn-best-endpoint"       # single endpoint for winner
s3_bucket                = "customer-churn-prediction-aws-project"
s3_raw_data              = f"s3://{s3_bucket}/raw/Telco-Customer-Churn.csv"
s3_processed_data        = f"s3://{s3_bucket}/processed/"
s3_model_artifacts       = f"s3://{s3_bucket}/model-artifacts"

# Image URIs resolved at pipeline-definition time
rf_image_uri  = image_uris.retrieve(framework="sklearn",  region=region, version="1.2-1")
xgb_image_uri = image_uris.retrieve(framework="xgboost",  region=region, version="1.7-1")

# -----------------------------------------------------------------------
# Step 1 - Preprocessing
# -----------------------------------------------------------------------
processor = SKLearnProcessor(
    framework_version="1.2-1",
    role=role,
    instance_type=processing_instance_type,
    instance_count=1,
    base_job_name="churn-preprocess",
    sagemaker_session=sess,
)

preprocessing_step = ProcessingStep(
    name="PreprocessingStep",
    processor=processor,
    code="../scripts/preprocess.py",
    inputs=[
        ProcessingInput(
            source=s3_raw_data,
            destination="/opt/ml/processing/input",
        )
    ],
    outputs=[
        ProcessingOutput(
            source="/opt/ml/processing/output",
            destination=s3_processed_data,
            output_name="processed_data",
        )
    ],
)

processed_data_uri = (
    preprocessing_step.properties
    .ProcessingOutputConfig.Outputs["processed_data"].S3Output.S3Uri
)

# -----------------------------------------------------------------------
# Step 2a - Random Forest training
#
# source_dir="../scripts" packages the entire scripts/ folder into
# model.tar.gz → so inference_rf.py is already inside when deployed.
#
# model_train_rf.py must save:
#   import joblib
#   joblib.dump(pipeline, "/opt/ml/model/model.joblib")
# -----------------------------------------------------------------------
rf_estimator = SKLearn(
    entry_point="model_train_rf.py",
    source_dir="../scripts",
    role=role,
    instance_type=training_instance_type,
    instance_count=1,
    framework_version="1.2-1",
    py_version="py3",
    output_path=s3_model_artifacts,
    base_job_name="rf-churn",
    sagemaker_session=sess,
)

training_step_rf = TrainingStep(
    name="TrainingStepRF",
    estimator=rf_estimator,
    inputs={"train": processed_data_uri},
)

# -----------------------------------------------------------------------
# Step 2b - XGBoost training
#
# source_dir="../scripts" also packages inference_xgb.py automatically.
#
# model_train_xgb.py must save:
#   import joblib
#   joblib.dump(pipeline, "/opt/ml/model/model.joblib")
# -----------------------------------------------------------------------
xgb_estimator = XGBoost(
    entry_point="model_train_xgb.py",
    source_dir="../scripts",
    role=role,
    instance_type=training_instance_type,
    instance_count=1,
    framework_version="1.7-1",
    py_version="py3",
    output_path=s3_model_artifacts,
    base_job_name="xgb-churn",
    sagemaker_session=sess,
)

training_step_xgb = TrainingStep(
    name="TrainingStepXGB",
    estimator=xgb_estimator,
    inputs={"train": processed_data_uri},
)

# -----------------------------------------------------------------------
# Step 3a - Evaluate Random Forest
#
# Uses SKLearnProcessor — RF model only needs sklearn + joblib.
# xgboost is NOT needed here since this evaluates the RF bundle only.
# -----------------------------------------------------------------------
eval_processor_rf = SKLearnProcessor(
    framework_version="1.2-1",
    role=role,
    instance_type=processing_instance_type,
    instance_count=1,
    base_job_name="churn-eval-rf",
    sagemaker_session=sess,
)

evaluation_step_rf = ProcessingStep(
    name="EvaluationStepRF",
    processor=eval_processor_rf,
    code="../scripts/evaluate.py",
    inputs=[
        ProcessingInput(
            source=training_step_rf.properties.ModelArtifacts.S3ModelArtifacts,
            destination="/opt/ml/processing/model",
        ),
        ProcessingInput(
            source=processed_data_uri,
            destination="/opt/ml/processing/test",
        ),
    ],
    outputs=[
        ProcessingOutput(
            source="/opt/ml/processing/evaluation",
            destination=f"{s3_model_artifacts}/evaluation/rf/",
            output_name="evaluation_rf",
        )
    ],
    depends_on=[training_step_rf],
)

# -----------------------------------------------------------------------
# Step 3b - Evaluate XGBoost
#
# MUST use the XGBoost container image — NOT SKLearnProcessor.
# joblib.load() on an XGBoost model bundle fails with
# "ModuleNotFoundError: No module named 'xgboost'" inside the SKLearn
# container because xgboost is not pre-installed there.
#
# ScriptProcessor with the official XGBoost image has both
# xgboost + sklearn available, so evaluate.py works without changes.
# -----------------------------------------------------------------------
eval_processor_xgb = ScriptProcessor(
    image_uri=xgb_image_uri,
    command=["python3"],
    role=role,
    instance_type=processing_instance_type,
    instance_count=1,
    base_job_name="churn-eval-xgb",
    sagemaker_session=sess,
)

evaluation_step_xgb = ProcessingStep(
    name="EvaluationStepXGB",
    processor=eval_processor_xgb,
    code="../scripts/evaluate.py",
    inputs=[
        ProcessingInput(
            source=training_step_xgb.properties.ModelArtifacts.S3ModelArtifacts,
            destination="/opt/ml/processing/model",
        ),
        ProcessingInput(
            source=processed_data_uri,
            destination="/opt/ml/processing/test",
        ),
    ],
    outputs=[
        ProcessingOutput(
            source="/opt/ml/processing/evaluation",
            destination=f"{s3_model_artifacts}/evaluation/xgb/",
            output_name="evaluation_xgb",
        )
    ],
    depends_on=[training_step_xgb],
)

# -----------------------------------------------------------------------
# Step 4a - Register Random Forest
# -----------------------------------------------------------------------
register_rf_step = RegisterModel(
    name="RegisterRFModel",
    estimator=rf_estimator,
    model_data=training_step_rf.properties.ModelArtifacts.S3ModelArtifacts,
    content_types=["text/csv", "application/json"],
    response_types=["application/json", "text/csv"],
    inference_instances=["ml.t2.medium", "ml.m5.large"],
    transform_instances=["ml.m5.large"],
    model_package_group_name=model_package_group_name,
    approval_status="PendingManualApproval",
    depends_on=[evaluation_step_rf],
)

# -----------------------------------------------------------------------
# Step 4b - Register XGBoost
# -----------------------------------------------------------------------
register_xgb_step = RegisterModel(
    name="RegisterXGBModel",
    estimator=xgb_estimator,
    model_data=training_step_xgb.properties.ModelArtifacts.S3ModelArtifacts,
    content_types=["text/csv", "application/json"],
    response_types=["application/json", "text/csv"],
    inference_instances=["ml.t2.medium", "ml.m5.large"],
    transform_instances=["ml.m5.large"],
    model_package_group_name=model_package_group_name,
    approval_status="PendingManualApproval",
    depends_on=[evaluation_step_xgb],
)

# -----------------------------------------------------------------------
# Step 5 - Model Comparison
#
# compare_models.py reads both evaluation.json files, compares AUC,
# and writes best_model.json with the winner's S3 model_data path,
# image_uri, and inference script name.
#
# model_data S3 URIs are pipeline properties — they can't be read from
# files inside the script, so they are passed as job_arguments.
# -----------------------------------------------------------------------
compare_step = ProcessingStep(
    name="ModelComparisonStep",
    processor=SKLearnProcessor(
        framework_version="1.2-1",
        role=role,
        instance_type=processing_instance_type,
        instance_count=1,
        base_job_name="churn-compare",
        sagemaker_session=sess,
    ),
    code="../scripts/model_compare.py",
    inputs=[
        ProcessingInput(
            source=evaluation_step_rf.properties
                   .ProcessingOutputConfig.Outputs["evaluation_rf"].S3Output.S3Uri,
            destination="/opt/ml/processing/rf",
        ),
        ProcessingInput(
            source=evaluation_step_xgb.properties
                   .ProcessingOutputConfig.Outputs["evaluation_xgb"].S3Output.S3Uri,
            destination="/opt/ml/processing/xgb",
        ),
    ],
    outputs=[
        ProcessingOutput(
            source="/opt/ml/processing/output",
            destination=f"{s3_model_artifacts}/best-model/",
            output_name="best_model",
        )
    ],
    job_arguments=[
        "--rf-model-data",  training_step_rf.properties.ModelArtifacts.S3ModelArtifacts,
        "--xgb-model-data", training_step_xgb.properties.ModelArtifacts.S3ModelArtifacts,
        "--rf-image-uri",   rf_image_uri,
        "--xgb-image-uri",  xgb_image_uri,
    ],
    depends_on=[register_rf_step, register_xgb_step],
)

# -----------------------------------------------------------------------
# Step 6 - Deploy best model
#
# deploy_endpoint_step.py reads best_model.json from the compare step,
# creates the SageMaker Model + EndpointConfig + Endpoint in sequence.
# Only ONE endpoint is created: churn-best-endpoint.
# -----------------------------------------------------------------------
deploy_best_step = ProcessingStep(
    name="DeployBestEndpoint",
    processor=SKLearnProcessor(
        framework_version="1.2-1",
        role=role,
        instance_type="ml.t3.medium",
        instance_count=1,
        base_job_name="deploy-best",
        sagemaker_session=sess,
    ),
    code="../scripts/deploy_endpoint_step.py",
    inputs=[
        ProcessingInput(
            source=compare_step.properties
                   .ProcessingOutputConfig.Outputs["best_model"].S3Output.S3Uri,
            destination="/opt/ml/processing/best",
        ),
    ],
    job_arguments=[
        "--endpoint-name",  best_endpoint_name,
        "--role-arn",       role,
        "--instance-type",  "ml.t2.medium",
        "--instance-count", "1",
    ],
    depends_on=[compare_step],
)

# -----------------------------------------------------------------------
# Assemble & run pipeline
# -----------------------------------------------------------------------
pipeline = Pipeline(
    name="ChurnPredictionPipeline",
    parameters=[
        processing_instance_type,
        training_instance_type,
        endpoint_instance_type,
        endpoint_instance_count,
    ],
    steps=[
        preprocessing_step,
        training_step_rf,
        training_step_xgb,
        evaluation_step_rf,
        evaluation_step_xgb,
        register_rf_step,
        register_xgb_step,
        compare_step,
        deploy_best_step,
    ],
    sagemaker_session=sess,
)

if __name__ == "__main__":
    pipeline.upsert(role_arn=role)
    execution = pipeline.start()
    print(f"Pipeline started: {execution.arn}")
    print("Waiting for completion...")
    execution.wait()

    info = execution.describe()
    status = info["PipelineExecutionStatus"]
    print(f"\nPipeline Execution Status: {status}")
    print("-" * 80)
    for step in info.get("PipelineExecutionSteps", []):
        print(f"Step  : {step.get('StepName')}")
        print(f"Status: {step.get('StepStatus')}")
        if step.get("FailureReason"):
            print(f"Error : {step.get('FailureReason')}")
        print("-" * 80)
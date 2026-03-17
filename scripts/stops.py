import sagemaker
from sagemaker.workflow.pipeline import Pipeline

sess = sagemaker.Session()
client = sess.sagemaker_client

# -------------------------------
# 1️⃣ Stop all active pipeline executions
# -------------------------------
pipelines = client.list_pipelines()['PipelineSummaries']
for pipeline in pipelines:
    pipeline_name = pipeline['PipelineName']
    executions = client.list_pipeline_executions(PipelineName=pipeline_name)['PipelineExecutionSummaries']
    for exe in executions:
        status = exe['PipelineExecutionStatus']
        if status in ['Executing', 'Stopping']:
            arn = exe['PipelineExecutionArn']
            client.stop_pipeline_execution(PipelineExecutionArn=arn)
            print(f"Stopping pipeline execution: {arn}")

# -------------------------------
# 2️⃣ Stop all active training jobs
# -------------------------------
training_jobs = client.list_training_jobs(StatusEquals="InProgress")['TrainingJobSummaries']
for job in training_jobs:
    name = job['TrainingJobName']
    client.stop_training_job(TrainingJobName=name)
    print(f"Stopped training job: {name}")

# -------------------------------
# 3️⃣ Stop all active processing jobs
# -------------------------------
processing_jobs = client.list_processing_jobs(StatusEquals="InProgress")['ProcessingJobSummaries']
for job in processing_jobs:
    name = job['ProcessingJobName']
    client.stop_processing_job(ProcessingJobName=name)
    print(f"Stopped processing job: {name}")

# -------------------------------
# 4️⃣ Delete all active endpoints
# -------------------------------
endpoints = client.list_endpoints()['Endpoints']
for ep in endpoints:
    ep_name = ep['EndpointName']
    status = ep['EndpointStatus']
    if status in ['InService', 'Creating', 'Updating']:
        client.delete_endpoint(EndpointName=ep_name)
        print(f"Deleted endpoint: {ep_name}")

# -------------------------------
# ✅ Done
# -------------------------------
print("All active pipelines, jobs, and endpoints have been stopped or deleted.")
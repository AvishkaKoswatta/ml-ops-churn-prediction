"""
app.py
------
Local Flask API — replaces API Gateway + Lambda for local development.

Exposes the same HTTP interface as the production API Gateway setup,
so your frontend/app code works identically in both environments.

Usage:
    pip install flask boto3
    python app.py

Endpoints:
    POST /predict        - single customer prediction
    POST /predict/batch  - batch predictions
    GET  /health         - health check

Production vs Local:
    Production : User → API Gateway → Lambda → SageMaker
    Local      : User → Flask (this file)  → SageMaker
"""

import json
import boto3
from flask import Flask, request, jsonify

# -----------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------
ENDPOINT_NAME = "churn-best-endpoint"
REGION        = "ap-south-1"

app     = Flask(__name__)
runtime = boto3.client("sagemaker-runtime", region_name=REGION)


def call_endpoint(customers: list) -> dict:
    """Call SageMaker endpoint with a list of customer records."""
    response = runtime.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(customers),
    )
    return json.loads(response["Body"].read())


def format_result(result: dict, index: int = 0) -> dict:
    """Format a single prediction from the endpoint response."""
    prediction  = result["predictions"][index]
    probability = result["probabilities"][index]
    threshold   = result.get("threshold", 0.5)
    model_type  = result.get("model_type", "unknown")

    return {
        "churn_prediction":  int(prediction),
        "churn_probability": round(float(probability), 4),
        "threshold":         round(float(threshold),   4),
        "model_type":        model_type,
        "message": (
            "Customer is likely to churn"
            if prediction == 1
            else "Customer is not likely to churn"
        ),
    }


# -----------------------------------------------------------------------
# Routes
# -----------------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    """Simple health check."""
    return jsonify({"status": "ok", "endpoint": ENDPOINT_NAME})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Single customer prediction.

    Request body:
        { "tenure": 12, "MonthlyCharges": 65.5, ... }

    Response:
        {
            "churn_prediction": 1,
            "churn_probability": 0.823,
            "threshold": 0.45,
            "model_type": "xgboost",
            "message": "Customer is likely to churn"
        }
    """
    try:
        customer = request.get_json()
        if not customer:
            return jsonify({"error": "Request body must be JSON"}), 400

        result   = call_endpoint([customer])
        response = format_result(result, index=0)
        return jsonify(response), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """
    Batch prediction for multiple customers.

    Request body:
        [
            { "tenure": 12, "MonthlyCharges": 65.5, ... },
            { "tenure": 60, "MonthlyCharges": 45.0, ... }
        ]

    Response:
        [
            { "churn_prediction": 1, "churn_probability": 0.82, ... },
            { "churn_prediction": 0, "churn_probability": 0.21, ... }
        ]
    """
    try:
        customers = request.get_json()
        if not customers or not isinstance(customers, list):
            return jsonify({"error": "Request body must be a JSON array"}), 400

        result    = call_endpoint(customers)
        responses = [format_result(result, i) for i in range(len(customers))]
        return jsonify(responses), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# -----------------------------------------------------------------------
# Run
# -----------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Starting local API server ...")
    print(f"Endpoint : {ENDPOINT_NAME}")
    print(f"Region   : {REGION}")
    print(f"Routes   :")
    print(f"  GET  http://localhost:5000/health")
    print(f"  POST http://localhost:5000/predict")
    print(f"  POST http://localhost:5000/predict/batch")
    app.run(host="0.0.0.0", port=5000, debug=True)
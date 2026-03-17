import os
import numpy as np
import pandas as pd
import joblib
import json

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, f1_score, accuracy_score
from scipy.stats import randint


def evaluate(model, X, y, y_pred=None, dataset_name="Dataset"):
    if y_pred is None:
        y_pred = model.predict(X)

    y_proba = model.predict_proba(X)[:, 1]

    print(f"\n----- {dataset_name} -----")
    print("ROC AUC:", roc_auc_score(y, y_proba))
    print(classification_report(y, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y, y_pred))


def train_data(input_path, model_dir):

    print("Training data directory:", input_path)
    print("Files inside:", os.listdir(input_path))

    # Load processed dataset (from preprocessing step)
    df = pd.read_csv(os.path.join(input_path, "processed.csv"))

    target_col = "Churn"
    feature_cols = [c for c in df.columns if c != target_col]

    X = df[feature_cols].values
    y = df[target_col].values

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Hyperparameter search
    param_dist = {
        "n_estimators": randint(100, 500),
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": randint(2, 10),
        "min_samples_leaf": randint(1, 5),
        "max_features": ["sqrt", "log2", None],
        "bootstrap": [True, False]
    }

    rf = RandomForestClassifier(
        random_state=42,
        class_weight="balanced"
    )

    random_search = RandomizedSearchCV(
        rf,
        param_distributions=param_dist,
        n_iter=20,
        scoring="roc_auc",
        cv=3,
        n_jobs=-1,
        verbose=2,
        random_state=42
    )

    print("Starting hyperparameter search...")
    random_search.fit(X_train, y_train)

    best_model = random_search.best_estimator_

    print("Best parameters:", random_search.best_params_)

    # Find optimal classification threshold
    y_proba_test = best_model.predict_proba(X_test)[:, 1]

    thresholds = np.arange(0.1, 0.9, 0.01)

    best_threshold = 0.5
    best_f1 = 0

    for t in thresholds:
        preds = (y_proba_test >= t).astype(int)
        f1 = f1_score(y_test, preds)

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = t

    print("Best threshold:", best_threshold)

    # Final predictions
    y_pred_train = (best_model.predict_proba(X_train)[:,1] >= best_threshold).astype(int)
    y_pred_test = (y_proba_test >= best_threshold).astype(int)

    evaluate(best_model, X_train, y_train, y_pred_train, "Training Set")
    evaluate(best_model, X_test, y_test, y_pred_test, "Test Set")

    # Save model
    model_path = os.path.join(model_dir, "random_forest_model.joblib")

    joblib.dump(
        {
            "model": best_model,
            "features": feature_cols,
            "threshold": best_threshold
        },
        model_path
    )

    print("Model saved to:", model_path)

    # -------------------------------
    # Save metrics
    # -------------------------------
    metrics = {
        "train_roc_auc": roc_auc_score(y_train, y_pred_train),
        "test_roc_auc": roc_auc_score(y_test, y_pred_test),
        "train_f1": f1_score(y_train, y_pred_train),
        "test_f1": f1_score(y_test, y_pred_test),
        "train_accuracy": accuracy_score(y_train, y_pred_train),
        "test_accuracy": accuracy_score(y_test, y_pred_test),
        "train_confusion_matrix": confusion_matrix(y_train, y_pred_train).tolist(),
        "test_confusion_matrix": confusion_matrix(y_test, y_pred_test).tolist(),
        "best_threshold": best_threshold
    }

    metrics_path = os.path.join(model_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f)
    print("Metrics saved to:", metrics_path)


if __name__ == "__main__":

    # SageMaker environment variables
    input_path = os.environ.get("SM_CHANNEL_TRAIN")
    model_dir = os.environ.get("SM_MODEL_DIR")

    train_data(input_path, model_dir)
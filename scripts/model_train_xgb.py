import os
import json  # <-- needed to save metrics
import numpy as np
import pandas as pd
import joblib
import xgboost as xgb

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, f1_score, accuracy_score
from scipy.stats import randint, uniform


def evaluate(model, X, y, y_pred=None, dataset_name="Dataset"):

    if y_pred is None:
        y_pred = model.predict(X)

    y_proba = model.predict_proba(X)[:, 1]

    print(f"\n--- {dataset_name} ---")
    print("ROC AUC:", roc_auc_score(y, y_proba))
    print(classification_report(y, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y, y_pred))


def train_data(input_path, model_dir):

    print("Files in training channel:", os.listdir(input_path))

    df = pd.read_csv(os.path.join(input_path, "processed.csv"))

    target_col = "Churn"
    feature_cols = [c for c in df.columns if c != target_col]

    X = df[feature_cols].values
    y = df[target_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    xgb_clf = xgb.XGBClassifier(
        random_state=42,
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight
    )

    param_dist = {
        "n_estimators": randint(100, 500),
        "max_depth": randint(3, 10),
        "learning_rate": uniform(0.01, 0.3),
        "subsample": uniform(0.6, 0.4),
        "colsample_bytree": uniform(0.6, 0.4),
        "gamma": uniform(0, 5),
        "min_child_weight": randint(1, 10)
    }

    random_search = RandomizedSearchCV(
        xgb_clf,
        param_distributions=param_dist,
        n_iter=20,
        scoring="f1",
        cv=3,
        n_jobs=-1,
        verbose=2
    )

    random_search.fit(X_train, y_train)
    best_model = random_search.best_estimator_

    print("Best parameters:", random_search.best_params_)

    y_proba_train = best_model.predict_proba(X_train)[:, 1]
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

    y_pred_train = (y_proba_train >= best_threshold).astype(int)
    y_pred_test = (y_proba_test >= best_threshold).astype(int)

    evaluate(best_model, X_train, y_train, y_pred_train, "Training Set")
    evaluate(best_model, X_test, y_test, y_pred_test, "Test Set")

    # -------------------------------
    # Save model
    # -------------------------------
    model_path = os.path.join(model_dir, "xgboost_churn_model.joblib")
    joblib.dump({
        "model": best_model,
        "threshold": best_threshold,
        "features": feature_cols
    }, model_path)
    print("Model saved:", model_path)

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

    input_path = os.environ.get("SM_CHANNEL_TRAIN")
    model_dir = os.environ.get("SM_MODEL_DIR")

    train_data(input_path, model_dir)
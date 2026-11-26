"""
Model Training with Experiment Tracking
---------------------------------------
1. Loads Xtrain/Xtest/ytrain/ytest downloaded from the 'data-splits'
   workflow artifact.
2. Builds a preprocessing + XGBoost pipeline.
3. Tunes it with GridSearchCV over a defined hyperparameter grid.
4. Logs EVERY parameter combination (nested MLflow runs) plus the best
   parameters and train/test metrics (parent run) to MLflow.
5. Applies a quality gate, then saves the best model to
   tourism_project/deployment/ so the workflow can commit it.
"""
import json
import os
import sys

import joblib
import mlflow
import pandas as pd
import xgboost as xgb
from sklearn.compose import make_column_transformer
from sklearn.metrics import (accuracy_score, classification_report,
                             f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---- MLflow setup ------------------------------------------------------
# In GitHub Actions an MLflow server is started on localhost:5000 before
# this script runs. Locally we fall back to a file store (./mlruns).
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("tourism-wellness-package")

MODEL_DIR = "tourism_project/deployment"
MODEL_PATH = os.path.join(MODEL_DIR, "best_tourism_model_v1.joblib")
MIN_TEST_F1 = float(os.getenv("MIN_TEST_F1", "0.60"))   # quality gate

# ---- Load the train/test splits (from the workflow artifact) ----------
Xtrain = pd.read_csv("Xtrain.csv")
Xtest = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").squeeze("columns")
ytest = pd.read_csv("ytest.csv").squeeze("columns")
print(f"Train {Xtrain.shape} | Test {Xtest.shape}")

# ---- Feature groups ----------------------------------------------------
numeric_features = [
    "Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting",
    "NumberOfFollowups", "PreferredPropertyStar", "NumberOfTrips",
    "Passport", "PitchSatisfactionScore", "OwnCar",
    "NumberOfChildrenVisiting", "MonthlyIncome",
]
categorical_features = [
    "TypeofContact", "Occupation", "Gender", "ProductPitched",
    "MaritalStatus", "Designation",
]

# Scale numerics, one-hot encode categoricals (unseen categories ignored)
preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features),
    (OneHotEncoder(handle_unknown="ignore"), categorical_features),
)

# ---- Model definition --------------------------------------------------
# Only ~19% of customers bought, so weight the positive class by the
# negative/positive ratio to stop the model ignoring buyers.
class_weight = ytrain.value_counts()[0] / ytrain.value_counts()[1]
xgb_model = xgb.XGBClassifier(
    scale_pos_weight=class_weight,
    random_state=42,
    eval_metric="logloss",
    n_jobs=-1,
)
model_pipeline = make_pipeline(preprocessor, xgb_model)

# Hyperparameter grid (prefix = pipeline step name)
param_grid = {
    "xgbclassifier__n_estimators": [100, 200, 300],
    "xgbclassifier__max_depth": [3, 5, 7],
    "xgbclassifier__learning_rate": [0.05, 0.1],
    "xgbclassifier__colsample_bytree": [0.6, 0.8],
    "xgbclassifier__subsample": [0.8, 1.0],
}

# F1 balances catching buyers (recall) against wasted sales calls
# (precision), which is the trade-off the marketing team cares about.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid_search = GridSearchCV(
    model_pipeline, param_grid, cv=cv, scoring="f1", n_jobs=-1
)


def metrics_for(y_true, y_pred, y_prob, prefix):
    return {
        f"{prefix}_accuracy": accuracy_score(y_true, y_pred),
        f"{prefix}_precision": precision_score(y_true, y_pred),
        f"{prefix}_recall": recall_score(y_true, y_pred),
        f"{prefix}_f1": f1_score(y_true, y_pred),
        f"{prefix}_roc_auc": roc_auc_score(y_true, y_prob),
    }


with mlflow.start_run(run_name="xgb_gridsearch") as parent:
    grid_search.fit(Xtrain, ytrain)

    # ---- Log every tuned parameter combination as a nested run ---------
    results = grid_search.cv_results_
    for i, params in enumerate(results["params"]):
        with mlflow.start_run(run_name=f"combo_{i:02d}", nested=True):
            mlflow.log_params({k.split("__")[1]: v for k, v in params.items()})
            mlflow.log_metric("cv_mean_f1", results["mean_test_score"][i])
            mlflow.log_metric("cv_std_f1", results["std_test_score"][i])
    print(f"Logged {len(results['params'])} parameter combinations")

    # ---- Best model ----------------------------------------------------
    best_model = grid_search.best_estimator_
    best_params = {k.split("__")[1]: v for k, v in grid_search.best_params_.items()}
    mlflow.log_params(best_params)
    mlflow.log_param("scale_pos_weight", round(class_weight, 3))
    mlflow.log_metric("best_cv_f1", grid_search.best_score_)
    print("Best parameters:", best_params)
    print(f"Best CV F1: {grid_search.best_score_:.4f}")

    # ---- Evaluate on train and test -----------------------------------
    ytr_prob = best_model.predict_proba(Xtrain)[:, 1]
    yte_prob = best_model.predict_proba(Xtest)[:, 1]
    ytr_pred = (ytr_prob >= 0.5).astype(int)
    yte_pred = (yte_prob >= 0.5).astype(int)

    all_metrics = {
        **metrics_for(ytrain, ytr_pred, ytr_prob, "train"),
        **metrics_for(ytest, yte_pred, yte_prob, "test"),
    }
    mlflow.log_metrics(all_metrics)

    print("\nTraining set report:")
    print(classification_report(ytrain, ytr_pred, digits=3))
    print("Test set report:")
    print(classification_report(ytest, yte_pred, digits=3))
    print(json.dumps({k: round(v, 4) for k, v in all_metrics.items()}, indent=2))

    # ---- Quality gate: only ship a model that is good enough ----------
    if all_metrics["test_f1"] < MIN_TEST_F1:
        sys.exit(f"[FAIL] Test F1 {all_metrics['test_f1']:.3f} "
                 f"below gate {MIN_TEST_F1}; model NOT saved.")

    # ---- Save the best model so the workflow can commit it ------------
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    mlflow.log_artifact(MODEL_PATH, artifact_path="model")
    print(f"\nQuality gate passed. Best model saved to {MODEL_PATH}")

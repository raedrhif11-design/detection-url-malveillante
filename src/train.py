import os
from pathlib import Path
import pandas as pd
import xgboost as xgb
import mlflow
import mlflow.xgboost
from mlflow.tracking import MlflowClient
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from features import extract_features_df

default_uri = Path("mlruns").resolve().as_uri()
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", default_uri)
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("phishing-url-detection")

df = pd.read_csv("data/raw/urls.csv")
X = extract_features_df(df["url"].tolist())
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

os.makedirs("data/reference", exist_ok=True)
X_train.sample(min(1000, len(X_train)), random_state=42).to_csv(
    "data/reference/reference_features.csv", index=False
)

params = {
    "n_estimators": 150,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "eval_metric": "logloss",
    "random_state": 42,
}

with mlflow.start_run() as run:
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    probas = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, preds), 4),
        "f1_score": round(f1_score(y_test, preds), 4),
        "roc_auc": round(roc_auc_score(y_test, probas), 4),
    }

    mlflow.log_params(params)
    mlflow.log_metrics(metrics)
    mlflow.xgboost.log_model(
        model,
        artifact_path="model",
        registered_model_name="phishing-url-detector",
    )

    client = MlflowClient()
    latest_version = client.search_model_versions("name='phishing-url-detector'")[0].version
    client.set_registered_model_alias("phishing-url-detector", "production", latest_version)

    print(f"Entraînement terminé ! Métriques : {metrics}")
    print(f"Modèle enregistré dans MLflow : phishing-url-detector v{latest_version} (@production)")

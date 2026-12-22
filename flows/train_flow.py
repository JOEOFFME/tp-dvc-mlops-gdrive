import json

import mlflow
import yaml
from prefect import flow, task

from common import MODEL_NAME, ROOT, TRACKING_URI, dvc

@task(retries=3, retry_delay_seconds=10, log_prints=True)
def sync_data():
    try:
        dvc("pull", "data/raw.csv")
    except Exception as e:
        print(f"dvc pull failed ({e}); rebuilding with the pipeline")
    dvc("repro", "prepare")

@task(retries=2, retry_delay_seconds=10)
def train_and_track() -> dict:
    dvc("repro", "-s", "-f", "train")   # always create a new MLflow run
    dvc("repro", "evaluate")
    return json.loads((ROOT / "models/run_info.json").read_text())

@task(log_prints=True)
def quality_gate(info: dict):
    limits = yaml.safe_load((ROOT / "params.yaml").read_text())["quality"]
    m = mlflow.MlflowClient(TRACKING_URI).get_run(info["run_id"]).data.metrics
    print(f"accuracy={m['accuracy']:.4f} roc_auc={m['roc_auc']:.4f}")
    if m["accuracy"] < limits["min_accuracy"] or m["roc_auc"] < limits["min_roc_auc"]:
        raise ValueError("Quality gate failed: model not promoted")

@task(log_prints=True)
def promote(info: dict):
    mlflow.set_tracking_uri(TRACKING_URI)
    version = mlflow.register_model(info["model_uri"], MODEL_NAME).version
    mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, "production", version)
    print(f"{MODEL_NAME} v{version} is now @production")

@flow(name="training-pipeline", log_prints=True)
def training_pipeline():
    sync_data()
    info = train_and_track()
    quality_gate(info)
    promote(info)

if __name__ == "__main__":
    training_pipeline()

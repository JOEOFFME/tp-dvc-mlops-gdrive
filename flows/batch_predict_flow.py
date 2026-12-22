import sys
from datetime import datetime

import mlflow
import pandas as pd
from prefect import flow, task

from common import MODEL_NAME, ROOT, TRACKING_URI

@task(retries=3, retry_delay_seconds=5)
def load_model():
    mlflow.set_tracking_uri(TRACKING_URI)
    version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, "production").version
    return mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}"), version

@task
def load_new_data() -> pd.DataFrame:
    path = ROOT / "data/new_data.csv"
    if not path.exists():   # simulate new, unlabeled data
        pd.read_csv(ROOT / "data/test.csv").drop(columns="target") \
          .sample(20, random_state=7).to_csv(path, index=False)
    return pd.read_csv(path)

@task(log_prints=True)
def score(model, version, df: pd.DataFrame):
    out = df.copy()
    out["prediction"] = model.predict(df)
    out["probability"] = model.predict_proba(df)[:, 1]
    out["model_version"] = version
    out["scored_at"] = datetime.now().isoformat(timespec="seconds")
    target = ROOT / "outputs/predictions_today.csv"
    target.parent.mkdir(exist_ok=True)
    out.to_csv(target, index=False)
    print(f"{len(out)} predictions with model v{version} -> {target}")

@flow(name="batch-prediction", log_prints=True)
def batch_prediction():
    model, version = load_model()
    score(model, version, load_new_data())

if __name__ == "__main__":
    if "--serve" in sys.argv:
        batch_prediction.serve(name="deployment-batch-quotidien", interval=60)
    else:
        batch_prediction()

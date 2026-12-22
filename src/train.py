import hashlib, json, os, subprocess
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (RocCurveDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

params = yaml.safe_load(open("params.yaml"))
p = params["train"]
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
X, y = train.drop(columns="target"), train["target"]
Xt, yt = test.drop(columns="target"), test["target"]

def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
mlflow.set_experiment("breast-cancer-rf")

with mlflow.start_run() as run:
    mlflow.log_params({**p, **{f"prepare.{k}": v for k, v in params["prepare"].items()},
                       "n_train_rows": len(train)})
    mlflow.set_tags({
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": str(bool(git("status", "--porcelain", "--", "src", "flows"))),
        "data_md5": hashlib.md5(Path("data/train.csv").read_bytes()).hexdigest(),
    })
    model = RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                   random_state=p["random_state"]).fit(X, y)

    # Curve: test ROC-AUC as trees are added
    total = np.zeros(len(Xt))
    for i, tree in enumerate(model.estimators_, 1):
        total += tree.predict_proba(Xt.values)[:, 1]
        if i % 5 == 0 or i == len(model.estimators_):
            mlflow.log_metric("roc_auc_by_trees", roc_auc_score(yt, total / i), step=i)

    pred, proba = model.predict(Xt), model.predict_proba(Xt)[:, 1]
    mlflow.log_metrics({
        "accuracy": accuracy_score(yt, pred), "precision": precision_score(yt, pred),
        "recall": recall_score(yt, pred), "f1": f1_score(yt, pred),
        "roc_auc": roc_auc_score(yt, proba),
    })
    fig = RocCurveDisplay.from_predictions(yt, proba).figure_
    mlflow.log_figure(fig, "plots/roc_curve.png")
    plt.close(fig)
    mlflow.log_artifact("params.yaml")

    info = mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle",
                                    signature=infer_signature(X, model.predict(X)))
    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, "models/model.pkl")
    Path("models/run_info.json").write_text(
        json.dumps({"run_id": run.info.run_id, "model_uri": info.model_uri}))

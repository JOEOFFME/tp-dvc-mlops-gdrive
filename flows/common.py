import os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MODEL_NAME = "breast-cancer-rf"

def dvc(*args):
    env = {**os.environ, "PYTHONUTF8": "1", "MLFLOW_TRACKING_URI": TRACKING_URI}
    subprocess.run([sys.executable, "-m", "dvc", *args], cwd=ROOT, env=env, check=True)

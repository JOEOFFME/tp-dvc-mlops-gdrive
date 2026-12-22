import pandas as pd
import yaml
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier

with open("params.yaml", "r") as f:
    params = yaml.safe_load(f)

train = pd.read_csv("data/train.csv")

X_train = train.drop(columns=["target"])
y_train = train["target"]

config = params["train"]

model = RandomForestClassifier(
    n_estimators=config["n_estimators"],
    max_depth=config["max_depth"],
    random_state=config["random_state"]
)

model.fit(X_train, y_train)

Path("models").mkdir(exist_ok=True)
joblib.dump(model, "models/model.pkl")

print("Model trained successfully.")
print(f"Training samples: {len(X_train)}")
print(f"Model saved to models/model.pkl")

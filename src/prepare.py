import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from pathlib import Path

with open("params.yaml", "r") as f:
    params = yaml.safe_load(f)

df = pd.read_csv("data/raw.csv")

X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=params["prepare"]["test_size"],
    random_state=params["prepare"]["random_state"],
    stratify=y
)

train = X_train.copy()
train["target"] = y_train

test = X_test.copy()
test["target"] = y_test

train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

print(f"Training set: {train.shape}")
print(f"Test set: {test.shape}")

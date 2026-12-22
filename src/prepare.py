import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

p = yaml.safe_load(open("params.yaml"))["prepare"]
df = pd.read_csv("data/raw.csv")
train, test = train_test_split(df, test_size=p["test_size"],
                               random_state=p["random_state"], stratify=df["target"])
# The test set never changes, so v1 and v2 stay comparable
if p["data_version"] == "v1":
    train, _ = train_test_split(train, train_size=0.5,
                                random_state=p["random_state"], stratify=train["target"])
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
print(f"Training set: {train.shape}  Test set: {test.shape}")

import gdown
from pathlib import Path

FILE_ID = "1-lFivgkpnOz11NtKgnRQ7DYhfjuJNJ_J"
OUTPUT = Path("data/raw.csv")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

url = f"https://drive.google.com/uc?id={FILE_ID}"

gdown.download(url, str(OUTPUT), quiet=False)

print(f"Dataset downloaded to {OUTPUT}")
print(f"File size: {OUTPUT.stat().st_size} bytes")

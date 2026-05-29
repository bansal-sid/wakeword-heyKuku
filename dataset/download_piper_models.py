import urllib.request
from pathlib import Path

models_dir = Path("./piper_models")
models_dir.mkdir(exist_ok=True)

base = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US"
files = [
    ("lessac/medium/en_US-lessac-medium.onnx",      "en_US-lessac-medium.onnx"),
    ("lessac/medium/en_US-lessac-medium.onnx.json", "en_US-lessac-medium.onnx.json"),
    ("ryan/medium/en_US-ryan-medium.onnx",           "en_US-ryan-medium.onnx"),
    ("ryan/medium/en_US-ryan-medium.onnx.json",      "en_US-ryan-medium.onnx.json"),
]

for url_path, filename in files:
    url = f"{base}/{url_path}"
    dest = models_dir / filename
    print(f"Downloading {filename} ...")
    urllib.request.urlretrieve(url, dest)
    print(f"  Saved to {dest}")

print("Done.")
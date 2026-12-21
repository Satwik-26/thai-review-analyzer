"""Download the public Wongnai review corpus (LGPL-3.0) into data/. Works on Windows, macOS and Linux."""
import io
import os
import urllib.request
import zipfile

URL = "https://github.com/wongnai/wongnai-corpus/raw/master/review/review_dataset.zip"


def get_data():
    if os.path.exists("data/w_review_train.csv"):
        return
    os.makedirs("data", exist_ok=True)
    print("Downloading Wongnai reviews (14 MB)...")
    with urllib.request.urlopen(URL) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall("data", members=["w_review_train.csv", "test_file.csv"])


if __name__ == "__main__":
    get_data()

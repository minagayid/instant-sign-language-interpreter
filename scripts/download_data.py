from __future__ import annotations

import argparse
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/ardamavi/Sign-Language-Digits-Dataset/archive/refs/heads/master.zip"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and normalize the real sign-language digit dataset.")
    parser.add_argument("--output", default="data/sign-language-digits")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        print(f"Dataset already exists at {output}; refusing to overwrite.")
        return
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "dataset.zip"
        print(f"Downloading {URL}")
        urllib.request.urlretrieve(URL, archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(tmp)
        root = next(Path(tmp).glob("Sign-Language-Digits-Dataset-*/Dataset"))
        for class_dir in sorted(root.iterdir()):
            if class_dir.is_dir():
                shutil.copytree(class_dir, output / class_dir.name, dirs_exist_ok=True)
    print(f"Normalized dataset written to {output}")


if __name__ == "__main__":
    main()

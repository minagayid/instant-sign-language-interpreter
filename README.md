# Instant Sign-Language Interpreter

A deployable computer-vision starter for recognizing **real hand-sign images** and translating them into text. The default training target is the public [Sign Language Digits Dataset](https://github.com/ardamavi/Sign-Language-Digits-Dataset) (10 static signs: `0`–`9`). It is intentionally honest about scope: this is a static-sign recognizer, not yet a complete continuous ASL language interpreter.

## What is included

- Reproducible dataset download from the public Sign Language Digits Dataset
- Transfer-learning training with MobileNetV3-Small
- Webcam inference with MediaPipe hand detection and temporal smoothing
- FastAPI JSON inference endpoint for deployment
- Streamlit webcam UI for local usage
- Docker image and GitHub Actions CI
- Tests for label parsing, smoothing, and API health behavior

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
python scripts/download_data.py
python scripts/train.py --data-dir data/sign-language-digits --epochs 8 --output artifacts/sign_digits.pt

# Browser UI
streamlit run app.py

# API
uvicorn signlang.api:app --host 0.0.0.0 --port 8000
curl http://localhost:8000/health
```

The API accepts an image upload:

```bash
curl -X POST http://localhost:8000/predict \
  -F image=@path/to/hand-sign.jpg
```

## Dataset layout

The downloader normalizes the upstream data into:

```text
data/sign-language-digits/
  0/*.JPG
  1/*.JPG
  ...
  9/*.JPG
```

You can also train on any ImageFolder-compatible dataset with one directory per class:

```bash
python scripts/train.py --data-dir /path/to/imagefolder --classes hello thanks yes no
```

## Training notes

The default model uses ImageNet normalization and a 224x224 input. A stratified train/validation split is created from the available images. The best checkpoint stores the class names, normalization, and model architecture so inference does not depend on hidden configuration.

For a real sign-language product, expand the data before making high-stakes claims: multiple signers, lighting/background variation, left and right hands, signer consent, regional dialects, non-manual markers, motion sequences, and a held-out signer-level test set are required.

## Continuous translation roadmap

1. Add signer-independent video datasets such as WLASL or AUTSL with appropriate licenses.
2. Detect/crop both hands, face, and pose landmarks.
3. Train a temporal model (TCN/Transformer) over frame embeddings.
4. Add word-boundary detection, language-model decoding, and confidence calibration.
5. Evaluate with signer-disjoint WER/CER and publish dataset/model cards.

## Responsible use

This repository is a research/deployment starter and must not be used as the sole communication channel for medical, legal, emergency, employment, or other high-stakes interactions. Do not claim broad ASL fluency from digit accuracy. Respect the licenses and consent requirements of every dataset and model used.

## License

Code is MIT licensed. Dataset terms remain those of the upstream dataset; see `DATASET.md`.

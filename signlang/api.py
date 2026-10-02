from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from .inference import SignPredictor

app = FastAPI(title="Instant Sign-Language Interpreter API", version="0.1.0")
_predictor: SignPredictor | None = None


def get_predictor() -> SignPredictor | None:
    global _predictor
    checkpoint = Path(os.getenv("SIGN_MODEL", "artifacts/sign_digits.pt"))
    if _predictor is None and checkpoint.exists():
        _predictor = SignPredictor(checkpoint)
    return _predictor


@app.get("/health")
def health() -> dict[str, str | bool]:
    ready = get_predictor() is not None
    return {"status": "ok", "model_loaded": ready}


@app.post("/predict")
async def predict(image: UploadFile = File(...)) -> dict[str, str | float]:
    predictor = get_predictor()
    if predictor is None:
        raise HTTPException(503, "No trained model found. Run scripts/download_data.py and scripts/train.py first.")
    content = await image.read()
    try:
        from .inference import image_from_bytes
        return predictor.predict(image_from_bytes(content))
    except Exception as exc:
        raise HTTPException(400, f"Could not decode image: {exc}") from exc

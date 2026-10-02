from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from .inference import SignPredictor, image_from_bytes
from .video_inference import get_video_predictor, temporary_upload

app = FastAPI(title="Instant Sign-Language Interpreter API", version="0.2.0")
_predictor: SignPredictor | None = None


def get_predictor() -> SignPredictor | None:
    global _predictor
    checkpoint = Path(os.getenv("SIGN_MODEL", "artifacts/sign_digits.pt"))
    if _predictor is None and checkpoint.exists(): _predictor = SignPredictor(checkpoint)
    return _predictor


@app.get("/health")
def health() -> dict[str, str | bool]:
    image_ready = get_predictor() is not None
    video_ready = get_video_predictor() is not None
    return {"status": "ok", "model_loaded": image_ready or video_ready, "image_model_loaded": image_ready, "video_model_loaded": video_ready}


@app.post("/predict")
async def predict(image: UploadFile = File(...)) -> dict[str, str | float]:
    predictor = get_predictor()
    if predictor is None: raise HTTPException(503, "No image model found.")
    try: return predictor.predict(image_from_bytes(await image.read()))
    except Exception as exc: raise HTTPException(400, f"Could not decode image: {exc}") from exc


async def _video_file(video: UploadFile) -> str:
    content = await video.read()
    if not content: raise HTTPException(400, "Empty video upload")
    return temporary_upload(content, Path(video.filename or "clip.mp4").suffix or ".mp4")


@app.post("/predict-video")
async def predict_video(video: UploadFile = File(...)) -> dict[str, str | float]:
    predictor = get_video_predictor()
    if predictor is None: raise HTTPException(503, "No temporal video model found. Train scripts/train_video.py first.")
    path = await _video_file(video)
    try: return predictor.predict_file(path)
    except Exception as exc: raise HTTPException(400, f"Could not decode video: {exc}") from exc
    finally: Path(path).unlink(missing_ok=True)


@app.post("/translate-video")
async def translate_video(video: UploadFile = File(...)) -> dict:
    predictor = get_video_predictor()
    if predictor is None: raise HTTPException(503, "No temporal video model found. Train scripts/train_video.py first.")
    path = await _video_file(video)
    try: return predictor.translate_file(path)
    except Exception as exc: raise HTTPException(400, f"Could not translate video: {exc}") from exc
    finally: Path(path).unlink(missing_ok=True)

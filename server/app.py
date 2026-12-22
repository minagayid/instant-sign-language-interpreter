"""Local server: webcam frames in, recognised text out.

Everything runs on your machine. The browser only captures the camera and
draws what the server sends back; the landmark extraction and the model both
live in this process, so the frames the model sees are exactly the frames it
was trained on.

    python -m uvicorn server.app:app --host 127.0.0.1 --port 8000
    # then open http://127.0.0.1:8000
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402

from signlang.features import LandmarkExtractor  # noqa: E402
from signlang.engine import Recognizer  # noqa: E402
from signlang.streaming import FrameBuffer, LatencyMeter  # noqa: E402
from signlang.text import render_words  # noqa: E402

MODELS = {
    "asl": ROOT / "models" / "asl_words.pt",
    "arsl": ROOT / "models" / "arsl_letters.pt",
}

app = FastAPI(title="Instant Sign Language Interpreter")

_state: dict = {}


def _load():
    if _state:
        return _state
    extractor = LandmarkExtractor(model_dir=str(ROOT / "models" / "mp"))
    models = {}
    for lang, path in MODELS.items():
        if not path.exists():
            continue
        models[lang] = Recognizer.from_checkpoint(lang, path)
    _state.update(extractor=extractor, models=models)
    return _state




def get_engine(lang: str):
    st = _load()
    if lang not in st["models"]:
        return None
    key = f"engine_{lang}"
    if key not in st:
        st[key] = st["models"][lang]
    return st[key]


@app.get("/")
def index():
    return FileResponse(ROOT / "server" / "static" / "index.html")


@app.get("/health")
def health():
    st = _load()
    return {
        "ok": True,
        "models": {
            lang: {"classes": len(m.classes), "checkpoint": str(MODELS[lang].name)}
            for lang, m in st["models"].items()
        },
    }


@app.get("/metrics")
def metrics():
    st = _load()
    out = {}
    for lang in ("asl", "arsl"):
        path = ROOT / "docs" / ("asl_words_metrics.json" if lang == "asl" else "arsl_letters_metrics.json")
        if path.exists():
            out[lang] = json.loads(path.read_text())
    return out


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    st = _load()
    extractor: LandmarkExtractor = st["extractor"]
    lang = "asl"
    engine = get_engine(lang)
    if engine:
        engine.decoder.reset()
    meter = LatencyMeter()
    try:
        while True:
            msg = await sock.receive()
            if msg.get("text"):
                payload = json.loads(msg["text"])
                if payload.get("type") == "set_language":
                    lang = payload.get("lang", "asl")
                    engine = get_engine(lang)
                    await sock.send_json({"type": "language", "lang": lang,
                                          "ok": engine is not None})
                elif payload.get("type") == "reset":
                    if engine:
                        engine.decoder.reset()
                    await sock.send_json({"type": "reset"})
                continue
            data = msg.get("bytes")
            if not data:
                continue
            if engine is None:
                await sock.send_json({"error": f"no model for {lang}"})
                continue
            t0 = time.perf_counter()
            import cv2

            arr = np.frombuffer(data, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue
            h, w = frame.shape[:2]
            scale = 480.0 / float(max(h, w))
            if scale < 1.0:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            feat = extractor.extract(rgb)
            t1 = time.perf_counter()
            out = engine.push(feat)
            t2 = time.perf_counter()
            meter.add(t2 - t0)
            await sock.send_json(
                {
                    "type": "prediction",
                    "lang": lang,
                    "label": out["label"],
                    "confidence": round(out["confidence"], 3),
                    "status": out["status"],
                    "emitted": out["emitted"],
                    "tier": out.get("tier"),
                    "text": out["text"],
                    "words": engine.decoder.words,
                    "tiers": engine.decoder.tiers,
                    "doubt": [d for _, d in render_words(
                        engine.decoder.words, engine.decoder.tiers, engine.decoder.confidences)],
                    "latency_ms": round(1000 * (t2 - t0), 1),
                    "extract_ms": round(1000 * (t1 - t0), 1),
                    "infer_ms": round(1000 * (t2 - t1), 1),
                    "latency": meter.stats(),
                }
            )
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # keep the socket informative instead of silent
        try:
            await sock.send_json({"error": str(exc)})
        except Exception:
            pass


@app.post("/translate-video")
async def translate_video(file: UploadFile = File(...), lang: str = "asl"):
    """Offline pass over an uploaded clip: the same code path, no webcam needed."""
    st = _load()
    engine = get_engine(lang)
    if engine is None:
        return JSONResponse({"error": f"no model for {lang}"}, status_code=400)
    tmp = ROOT / "server" / "_upload.tmp"
    tmp.write_bytes(await file.read())
    try:
        from signlang.features import extract_video

        feats, fps = extract_video(str(tmp), st["extractor"], max_side=480)
    finally:
        tmp.unlink(missing_ok=True)
    if feats.shape[0] == 0:
        return JSONResponse({"error": "no frames decoded"}, status_code=400)

    engine.reset()
    timeline = []
    latencies = []
    step = max(1, engine.window // 4) if not engine.static else 1
    for i in range(feats.shape[0]):
        t0 = time.perf_counter()
        out = engine.push(feats[i])
        latencies.append(time.perf_counter() - t0)
        if i % step == 0:
            timeline.append(dict(frame=i, label=out.get("label"), confidence=round(out.get("confidence", 0), 3),
                                 status=out.get("status"), text=out.get("text")))
    lat = np.array(latencies) * 1000
    return {
        "lang": lang,
        "frames": int(feats.shape[0]),
        "video_fps": round(fps, 2),
        "glosses": engine.decoder.words,
        "tiers": engine.decoder.tiers,
        "text": engine.render(),
        "inference_ms": {
            "mean": round(float(lat.mean()), 2),
            "p95": round(float(np.percentile(lat, 95)), 2),
            "max": round(float(lat.max()), 2),
        },
        "timeline": timeline[:: max(1, len(timeline) // 60)],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))

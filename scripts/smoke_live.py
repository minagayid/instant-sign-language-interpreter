"""End-to-end smoke test of the live path, without a camera.

Starts the real server, then behaves like the browser page: opens the
WebSocket, streams JPEG frames from real video clips at ~15 fps, and prints
what a reader would have seen. Also exercises the offline /translate-video
endpoint. This is the closest check to a webcam run that a headless machine
can do.

    python scripts/smoke_live.py --clips /path/to/clips --n 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


async def stream_clip(uri: str, path: str, fps: float = 15.0):
    import cv2
    import websockets

    cap = cv2.VideoCapture(path)
    frames, latencies = [], []
    async with websockets.connect(uri, max_size=None) as ws:
        await ws.send(json.dumps({"type": "set_language", "lang": "asl"}))
        await ws.recv()
        last_text = ""
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            s = 480.0 / max(h, w)
            if s < 1:
                frame = cv2.resize(frame, (int(w * s), int(h * s)))
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if not ok:
                continue
            t0 = time.perf_counter()
            await ws.send(buf.tobytes())
            msg = json.loads(await ws.recv())
            latencies.append(1000 * (time.perf_counter() - t0))
            if msg.get("type") == "prediction":
                last_text = msg.get("text", last_text)
                frames.append(dict(label=msg.get("label"), status=msg.get("status"),
                                   conf=msg.get("confidence"), text=msg.get("text")))
            await asyncio.sleep(max(0.0, 1.0 / fps - (time.perf_counter() - t0)))
    cap.release()
    return dict(clip=os.path.basename(path), frames=len(frames), text=last_text,
                latency_ms=dict(p50=round(float(np.percentile(latencies, 50)), 1),
                                p95=round(float(np.percentile(latencies, 95)), 1)),
                statuses=sorted({f["status"] for f in frames}),
                committed=[f["text"].split()[-1] for f in frames if f["status"] == "committed"])


async def main_async(args):
    env = dict(os.environ, PORT=str(args.port))
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "server.app:app", "--host", "127.0.0.1", "--port", str(args.port)],
        cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        import httpx

        for _ in range(60):
            try:
                r = httpx.get(f"http://127.0.0.1:{args.port}/health", timeout=1.0)
                if r.status_code == 200:
                    print("health:", json.dumps(r.json()))
                    break
            except Exception:
                await asyncio.sleep(0.5)
        clips = sorted(Path(args.clips).glob("*"))[: args.n]
        out = []
        for c in clips:
            res = await stream_clip(f"ws://127.0.0.1:{args.port}/ws", str(c))
            out.append(res)
            print(json.dumps(res, ensure_ascii=False))
        # offline endpoint
        if clips:
            with open(clips[0], "rb") as fh:
                r = httpx.post(
                    f"http://127.0.0.1:{args.port}/translate-video",
                    files={"file": (clips[0].name, fh, "video/mp4")},
                    params={"lang": "asl"},
                    timeout=120,
                )
            j = r.json()
            print("translate-video:", json.dumps({k: j.get(k) for k in ("frames", "glosses", "text", "inference_ms")}))
        json.dump(out, open(ROOT / "docs" / "smoke_live.json", "w"), indent=1)
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    asyncio.run(main_async(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

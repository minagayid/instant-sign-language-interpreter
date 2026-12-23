"""Render a demo clip: real video in, the live caption stream out.

Nothing here is staged. Each frame is pushed through the same Recognizer the
webcam page uses, and the caption panel shows exactly what the decoder returned
for that frame, including the marked guesses.

    python scripts/make_demo.py --out docs/demo.mp4
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from signlang.engine import Recognizer  # noqa: E402
from signlang.features import LandmarkExtractor  # noqa: E402
from signlang.render import FPS, H, PANEL_X, W, font, letterbox, panel, title_card  # noqa: E402
from signlang.text import word_view  # noqa: E402

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True, help="JSON list of {vid, gloss, path}")
    ap.add_argument("--out", default="docs/demo.mp4")
    ap.add_argument("--title", default="Instant Sign Language Interpreter")
    ap.add_argument("--subtitle", default="28 ASL signs, clips from signers the model never saw, live decoder output")
    args = ap.parse_args()

    import cv2

    clips = json.loads(Path(args.clips).read_text())
    rec = Recognizer.from_checkpoint("asl", ROOT / "models" / "asl_words.pt")
    extractor = LandmarkExtractor(model_dir=str(ROOT / "models" / "mp"))

    tmp = Path(tempfile.mkdtemp(prefix="demo-"))
    n = 0

    def emit(img):
        nonlocal n
        img.save(tmp / f"{n:05d}.png")
        n += 1

    for _ in range(30):
        emit(title_card(args.title, args.subtitle))

    for clip in clips:
        rec.reset()
        cap = cv2.VideoCapture(clip["path"])
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            s = 480.0 / max(h, w)
            if s < 1:
                frame = cv2.resize(frame, (int(w * s), int(h * s)))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            feat = extractor.extract(rgb)
            out = rec.push(feat)
            left = letterbox(rgb, PANEL_X, H)
            right = panel(out["text"], out["status"], clip["gloss"],
                          word_view(rec.decoder.words, rec.decoder.tiers, rec.decoder.confidences))
            canvas = Image.new("RGB", (W, H))
            canvas.paste(left, (0, 0))
            canvas.paste(right, (PANEL_X, 0))
            emit(canvas)
        cap.release()
        # hold the final caption for a moment so a reader can take it in
        last = right.copy()
        for _ in range(20):
            canvas = Image.new("RGB", (W, H))
            canvas.paste(left, (0, 0))
            canvas.paste(last, (PANEL_X, 0))
            emit(canvas)

    for _ in range(90):
        emit(title_card("What the numbers mean", "measured on signers the model never trained on", summary_lines()))

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS),
        "-i", str(tmp / "%05d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26",
        "-movflags", "+faststart", str(out_path),
    ]
    subprocess.run(cmd, check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB, {n} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

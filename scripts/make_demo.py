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
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from signlang.engine import Recognizer  # noqa: E402
from signlang.features import LandmarkExtractor  # noqa: E402
from signlang.text import word_view  # noqa: E402

W, H = 1080, 540
PANEL_X = 600
FPS = 15

FONT_DIR = "/usr/share/fonts/truetype/dejavu"
F_BOLD = os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf")
F_REG = os.path.join(FONT_DIR, "DejaVuSans.ttf")
F_ITAL = os.path.join(FONT_DIR, "DejaVuSans-Oblique.ttf")


def font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def wrap(draw, text, fnt, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if draw.textlength(trial, font=fnt) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def panel(text, status, gloss, words_view):
    img = Image.new("RGB", (W - PANEL_X, H), (13, 17, 23))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W - PANEL_X - 1, H - 1], outline=(48, 54, 61))
    d.text((28, 26), "READER", font=font(F_BOLD, 15), fill=(139, 148, 158))

    # caption, wrapping, with guesses dimmed and italic
    body = font(F_BOLD, 34)
    ital = font(F_ITAL, 34)
    y = 70
    segments = []
    if text:
        for i, part in enumerate(text.split("(maybe:")):
            if not part.strip():
                continue
            if i == 0:
                segments.append((part.strip(), body, (230, 237, 243)))
            else:
                segments.append(("(maybe: " + part.strip(), ital, (210, 153, 34)))
    if not segments:
        d.text((28, y), "…", font=body, fill=(88, 96, 105))

    # simple greedy layout: wrap the plain and the guess runs separately
    cursor_x, cursor_y = 28, y
    for chunk, fnt, colour in segments:
        for line in wrap(d, chunk.strip(), fnt, W - PANEL_X - 56):
            d.text((cursor_x, cursor_y), line, font=fnt, fill=colour)
            cursor_y += 44

    colours = {"committed": (63, 185, 80), "guessed": (210, 153, 34),
               "listening": (88, 166, 255), "uncertain": (210, 153, 34),
               "out_of_vocabulary": (248, 81, 73), "idle": (139, 148, 158),
               "warming_up": (139, 148, 158)}
    badge = status.replace("_", " ")
    d.rectangle([28, H - 150, 28 + 12 * len(badge) + 24, H - 116], outline=(48, 54, 61))
    d.text((40, H - 144), badge, font=font(F_REG, 16), fill=colours.get(status, (230, 237, 243)))

    chips_x = 28
    for v in words_view[-3:]:
        label = v["word"] + (f" {round(100 * v['confidence'])}%" if v["confidence"] is not None else "")
        fnt = font(F_ITAL if v["doubt"] else F_REG, 15)
        w = d.textlength(label, font=fnt) + 20
        d.rounded_rectangle([chips_x, H - 96, chips_x + w, H - 66], radius=14, outline=(48, 54, 61))
        d.text((chips_x + 10, H - 92), label, font=fnt,
               fill=(210, 153, 34) if v["doubt"] else (230, 237, 243))
        chips_x += w + 8

    label = f"signer signed: {gloss}"
    if len(label) > 46:
        label = label[:43] + "..."
    d.text((28, H - 40), label, font=font(F_REG, 15), fill=(88, 96, 105))
    last = words_view[-1] if words_view else None
    if last and last["confidence"] is not None:
        d.text((W - PANEL_X - 28, H - 40), f"last word {round(100 * last['confidence'])}%",
               font=font(F_REG, 15), fill=(88, 96, 105), anchor="ra")
    return img


def title_card(text, sub, lines=()):
    img = Image.new("RGB", (W, H), (13, 17, 23))
    d = ImageDraw.Draw(img)
    d.text((60, H // 2 - 90), text, font=font(F_BOLD, 34), fill=(230, 237, 243))
    d.text((60, H // 2 - 34), sub, font=font(F_REG, 18), fill=(139, 148, 158))
    y = H // 2 + 18
    for line in lines:
        d.text((60, y), line, font=font(F_REG, 17), fill=(139, 148, 158))
        y += 30
    return img


def summary_lines():
    """End card: the measured numbers, read from the evaluation file."""
    path = ROOT / "docs" / "live_eval.json"
    if not path.exists():
        return []
    e = json.loads(path.read_text())
    return [
        f"{e['vocab_clips']} held-out clips from {len(e['held_out_signers'])} signers the model never saw",
        f"something on screen for {100 * e['coverage']:.0f}% of signs; "
        f"committed words {100 * e['accuracy_when_committed']:.0f}% correct, "
        f"marked guesses {100 * e.get('accuracy_when_guessed', 0):.0f}% correct",
        f"{100 * e['accuracy_overall']:.0f}% of signs come out right overall",
        f"out-of-vocabulary signs: {100 * e.get('oov_false_commit_only_rate', 0):.0f}% produce a wrong committed word, "
        f"{100 * (e['oov_false_commit_rate'] - e.get('oov_false_commit_only_rate', 0)):.0f}% a marked guess",
        "full numbers and per-sign tables: docs/RESULTS.md",
    ]


def letterbox(frame, w, h):
    ih, iw = frame.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = int(iw * s), int(ih * s)
    resized = Image.fromarray(frame).resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (w, h), (0, 0, 0))
    canvas.paste(resized, ((w - nw) // 2, (h - nh) // 2))
    return canvas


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

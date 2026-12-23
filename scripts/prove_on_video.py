"""Prove the whole path on video, not on a camera and not on a test.

Takes recorded clips whose signed word is known, runs the exact live path over
each frame (landmarks -> window -> decoder), and records what the captioner put
on screen and when, next to what was actually signed. Optionally renders a clip
so a person can watch it.

    python scripts/prove_on_video.py --clips proof_clips.json --out docs/video_proof.json
    python scripts/prove_on_video.py --clips proof_clips.json --video docs/proof.mp4
"""

from __future__ import annotations

import argparse
import json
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
from signlang.render import FPS, H, PANEL_X, W, letterbox, panel, title_card  # noqa: E402
from signlang.text import word_view  # noqa: E402


def run_clip(path: str, rec: Recognizer, extractor: LandmarkExtractor, gloss: str, render=None):
    import cv2

    rec.reset()
    cap = cv2.VideoCapture(path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    if not fps or fps > 120:
        fps = 15.0
    timeline = []
    first = None
    frames = 0
    last_panel = None
    last_left = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        s = 480.0 / max(h, w)
        if s < 1:
            frame = cv2.resize(frame, (int(w * s), int(h * s)))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        out = rec.push(extractor.extract(rgb))
        frames += 1
        if out.get("emitted") and first is None:
            first = dict(at_s=round(frames / fps, 2), word=out["emitted"], tier=out.get("tier"))
        if frames % 5 == 0:
            timeline.append(dict(t=round(frames / fps, 2), status=out["status"], text=out["text"]))
        if render is not None:
            if float(np.asarray(rgb).mean()) > 8 or last_left is None:
                last_left = letterbox(rgb, PANEL_X, H)
            last_panel = panel(out["text"], out["status"], gloss,
                               word_view(rec.decoder.words, rec.decoder.tiers, rec.decoder.confidences))
            canvas = Image.new("RGB", (W, H))
            canvas.paste(last_left, (0, 0))
            canvas.paste(last_panel, (PANEL_X, 0))
            render(canvas)
    cap.release()
    rec.decoder.flush()

    words = list(rec.decoder.words)
    tiers = list(rec.decoder.tiers)
    shown = words[0] if words else None
    verdict = ("silent" if not shown else
               "correct" if shown == gloss else
               "wrong-committed" if tiers[0] == "commit" else "wrong-guess")
    if render is not None and last_panel is not None and last_left is not None:
        for _ in range(int(1.5 * FPS)):
            canvas = Image.new("RGB", (W, H))
            canvas.paste(last_left, (0, 0))
            canvas.paste(last_panel, (PANEL_X, 0))
            render(canvas)
    return dict(clip=Path(path).name, signed=gloss, frames=frames, duration_s=round(frames / fps, 2),
                first_output=first, text=rec.render(), words=words, tiers=tiers,
                verdict=verdict, timeline=timeline)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True, help="JSON list of {path, gloss}")
    ap.add_argument("--out", default="docs/video_proof.json")
    ap.add_argument("--video", default="", help="optional path for a rendered proof clip")
    args = ap.parse_args()

    clips = json.loads(Path(args.clips).read_text())
    rec = Recognizer.from_checkpoint("asl", ROOT / "models" / "asl_words.pt")
    extractor = LandmarkExtractor(model_dir=str(ROOT / "models" / "mp"))

    tmp = None
    emit = None
    n = 0
    if args.video:
        tmp = Path(tempfile.mkdtemp(prefix="proof-"))

        def emit(img):
            nonlocal n
            img.save(tmp / f"{n:05d}.png")
            n += 1

        for _ in range(20):
            emit(title_card("Proving the path on video",
                            "recorded clips, live decoder, the signed word printed underneath"))

    rows = [run_clip(c["path"], rec, extractor, c["gloss"], emit) for c in clips]

    summary = dict(
        clips=len(rows),
        correct=sum(r["verdict"] == "correct" for r in rows),
        wrong_committed=sum(r["verdict"] == "wrong-committed" for r in rows),
        wrong_guess=sum(r["verdict"] == "wrong-guess" for r in rows),
        silent=sum(r["verdict"] == "silent" for r in rows),
        note="each clip runs through the same Recognizer the webcam page uses; nothing is replayed from a stored prediction",
    )
    print(json.dumps(summary, indent=1))
    for r in rows:
        first = r["first_output"]
        print(f"  {r['signed']:>10s} -> {r['text'] or '(nothing)':<28s} "
              f"{r['verdict']:<16s} {'' if not first else str(first['at_s']) + 's ' + first['tier']}")

    if args.video and tmp is not None:
        out = ROOT / args.video
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS),
                        "-i", str(tmp / "%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "26", "-movflags", "+faststart", str(out)], check=True)
        summary["video"] = args.video
        print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")

    (ROOT / args.out).write_text(json.dumps(dict(summary=summary, clips=rows), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

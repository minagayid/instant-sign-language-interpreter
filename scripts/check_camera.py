"""One command to check the thing that cannot be checked without a camera.

    python scripts/check_camera.py            # ASL words
    python scripts/check_camera.py --lang arsl

It opens the default webcam, runs the same Recognizer the page uses, and prints
a verdict. What a pass looks like:

  camera frames            - a webcam was found and delivered frames
  hands detected >= 50%    - MediaPipe sees the signer's hands in most frames
  loop >= 12 fps           - the loop keeps up with a conversation
  something recognised     - at least one word/letter after signing three signs

The last line is the honest one: if hands are detected but nothing is ever
recognised, the model is not matching this camera, this light or this signer.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from signlang.engine import Recognizer  # noqa: E402
from signlang.features import LandmarkExtractor  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="asl", choices=["asl", "arsl"])
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    import cv2

    ckpt = ROOT / "models" / ("arsl_letters.pt" if args.lang == "arsl" else "asl_words.pt")
    rec = Recognizer.from_checkpoint(args.lang, ckpt)
    extractor = LandmarkExtractor(model_dir=str(ROOT / "models" / "mp"))

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("FAIL  camera: could not open camera", args.camera)
        return 2

    print(f"camera opened. Sign three {args.lang.upper()} signs, one at a time, with a pause between.")
    print(f"running for {args.seconds:.0f}s ...")

    t0 = time.time()
    frames = hand_frames = 0
    latencies = []
    last_words = 0
    while time.time() - t0 < args.seconds:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        s = 480.0 / max(h, w)
        if s < 1:
            frame = cv2.resize(frame, (int(w * s), int(h * s)))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        t1 = time.perf_counter()
        feat = extractor.extract(rgb)
        rec.push(feat)
        latencies.append(time.perf_counter() - t1)
        frames += 1
        if feat[21] > 0 or feat[85] > 0 or feat[149] > 0:
            hand_frames += 1
        if len(rec.decoder.words) > last_words:
            last_words = len(rec.decoder.words)
            print(f"  {time.time() - t0:5.1f}s  {rec.render()}")
        cv2.imshow("check_camera (q to stop)", cv2.flip(frame, 1))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    rec.decoder.flush()

    fps = frames / max(1e-6, time.time() - t0)
    hand_rate = hand_frames / max(1, frames)
    lat = np.array(latencies) * 1000
    verdict = [
        ("camera frames", frames > 30),
        ("hands detected >= 50%", hand_rate >= 0.5),
        ("loop >= 12 fps", fps >= 12),
        ("something recognised", bool(rec.decoder.words)),
    ]

    print()
    print(f"frames {frames}   hands in {hand_rate * 100:.0f}%   loop {fps:.1f} fps   "
          f"per-frame {lat.mean():.0f} ms (p95 {np.percentile(lat, 95):.0f} ms)")
    print(f"words: {rec.render() or '(nothing)'}")
    for name, passed in verdict:
        print(f"{'PASS' if passed else 'FAIL'}  {name}")
    ok = all(p for _, p in verdict)
    print("\nRESULT:", "PASS - the camera path works" if ok else
          "FAIL - see the line above that failed; the README's limits section says what it means")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

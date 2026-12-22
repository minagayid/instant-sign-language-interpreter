"""Measure the live path on real video input.

Two numbers matter for a live interpreter and they are measured separately:

  * per-frame latency: JPEG decode + landmark extraction + model + decoder,
    the work that happens between a camera frame arriving and text appearing;
  * end-to-end clip latency: how long the same path takes to caption a whole
    recorded clip, which is what a reader actually experiences as lag.

    python scripts/benchmark.py --clips /path/to/clips --n 24
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as stats
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from signlang.features import LandmarkExtractor, hands_only  # noqa: E402
from signlang.model import load_checkpoint  # noqa: E402
from signlang.streaming import DecoderConfig, FrameBuffer, SignDecoder  # noqa: E402


def pct(vals, p):
    if not vals:
        return None
    vals = sorted(vals)
    return round(1000 * vals[min(len(vals) - 1, int(p / 100 * len(vals)))], 1)


def run_clip(path, extractor, model, classes, lang, static):
    import cv2
    import torch

    cap = cv2.VideoCapture(path)
    buf = FrameBuffer(size=1 if static else 32, dim=128 if static else 156)
    dec = SignDecoder(classes, DecoderConfig(threshold=0.6 if static else 0.55,
                                             stable_frames=8 if static else 6))
    stage = dict(decode=[], extract=[], model=[])
    frames = 0
    t_start = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        s = 480.0 / max(h, w)
        if s < 1:
            frame = cv2.resize(frame, (int(w * s), int(h * s)))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        t1 = time.perf_counter()
        feat = extractor.extract(rgb)
        t2 = time.perf_counter()
        buf.push(hands_only(feat) if static else feat)
        if buf.full():
            x = torch.tensor(buf.array()[None, :, :])
            with torch.no_grad():
                probs = model(x).softmax(1)[0].numpy()
            dec.step(probs)
        t3 = time.perf_counter()
        stage["decode"].append(t1 - t0)
        stage["extract"].append(t2 - t1)
        stage["model"].append(t3 - t2)
        frames += 1
    cap.release()
    total = time.perf_counter() - t_start
    return dict(
        clip=os.path.basename(path),
        frames=frames,
        wall_s=round(total, 2),
        fps=round(frames / total, 1) if total else None,
        text=" ".join(dec.words),
        words=dec.words,
        stages={k: dict(p50_ms=pct(v, 50), p95_ms=pct(v, 95), mean_ms=round(1000 * stats.mean(v), 1))
                for k, v in stage.items() if v},
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--lang", default="asl")
    ap.add_argument("--out", default="docs/latency.json")
    args = ap.parse_args()

    static = args.lang == "arsl"
    ckpt = ROOT / "models" / ("arsl_letters.pt" if static else "asl_words.pt")
    model, classes, _ = load_checkpoint(ckpt)
    extractor = LandmarkExtractor(model_dir=str(ROOT / "models" / "mp"))

    clips = sorted(Path(args.clips).glob("*"))[: args.n]
    results = [run_clip(str(c), extractor, model, classes, args.lang, static) for c in clips]
    per_frame = [r["wall_s"] / max(1, r["frames"]) for r in results]
    summary = dict(
        lang=args.lang,
        clips=len(results),
        frames=sum(r["frames"] for r in results),
        per_frame_ms=dict(p50=pct(per_frame, 50), p95=pct(per_frame, 95), mean=round(1000 * stats.mean(per_frame), 1)),
        clip_wall_s=dict(p50=pct([r["wall_s"] for r in results], 50), p95=pct([r["wall_s"] for r in results], 95)),
        stages={k: dict(p50_ms=pct([r["stages"][k]["p50_ms"] / 1000 for r in results if r["stages"].get(k)], 50),
                        p95_ms=pct([r["stages"][k]["p95_ms"] / 1000 for r in results if r["stages"].get(k)], 95))
                for k in ("decode", "extract", "model")},
        clips_detail=results,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "clips_detail"}, indent=1))
    os.makedirs(os.path.dirname(ROOT / args.out) or ".", exist_ok=True)
    json.dump(summary, open(ROOT / args.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Extract MediaPipe landmark features from a set of video files.

Writes one .npz per video under the output directory, plus a JSON index that
records the gloss, signer id, and sign boundaries (in feature-frame units).

Usage:
    python scripts/extract_features.py \
        --manifest /path/manifest_raw.json \
        --video-dir /path/videos \
        --out /path/features/asl \
        --target-fps 15
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from signlang.features import FEATURE_DIM, FEATURE_VERSION, LandmarkExtractor  # noqa: E402


def extract_one(path: str, extractor: LandmarkExtractor, target_fps: float, max_frames: int):
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not np.isfinite(fps) or fps < 1 or fps > 240:
        fps = 30.0
    stride = max(1, int(round(fps / target_fps)))
    step_ms = int(round(1000.0 * stride / fps))
    feats = []
    idx = 0
    while len(feats) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            h, w = frame.shape[:2]
            scale = 480.0 / float(max(h, w))
            if scale < 1.0:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # MediaPipe requires strictly increasing timestamps across the whole
            # session, so the extractor keeps its own counter (video-relative
            # timestamps would collide between clips).
            feats.append(extractor.extract(rgb))
        idx += 1
    cap.release()
    if not feats:
        return None
    return np.stack(feats).astype(np.float32), fps, stride, step_ms


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--video-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-fps", type=float, default=15.0)
    ap.add_argument("--max-frames", type=int, default=600)
    ap.add_argument("--time-budget", type=float, default=0.0, help="seconds; 0 = no limit")
    args = ap.parse_args()

    manifest = json.load(open(args.manifest))
    rows = [dict(r, kind="vocab") for r in manifest["rows"]]
    rows += [dict(r, kind="other") for r in manifest["other"]]
    os.makedirs(args.out, exist_ok=True)
    index_path = os.path.join(args.out, "index.json")
    index = json.load(open(index_path)) if os.path.exists(index_path) else {}

    extractor = LandmarkExtractor()
    t0 = time.time()
    done = failed = 0
    for r in rows:
        vid = r["video_id"]
        if vid in index:
            continue
        if args.time_budget and time.time() - t0 > args.time_budget:
            print(f"[budget] stopping after {done} videos", flush=True)
            break
        path = os.path.join(args.video_dir, f"{vid}{r['ext']}")
        if not os.path.exists(path):
            failed += 1
            continue
        try:
            res = extract_one(path, extractor, args.target_fps, args.max_frames)
        except Exception as exc:  # corrupt clip, codec, ...
            print(f"[skip] {vid}: {exc}", flush=True)
            failed += 1
            continue
        if res is None:
            failed += 1
            continue
        feats, fps, stride, _ = res
        np.save(os.path.join(args.out, f"{vid}.npy"), feats)
        eff_fps = fps / stride
        start = r.get("start") or -1
        end = r.get("end") or -1
        index[vid] = dict(
            gloss=r["gloss"],
            signer=r.get("signer"),
            kind=r["kind"],
            source=r.get("source"),
            start_frame=int(max(0, start - 1)) if start and start > 0 else -1,
            end_frame=int(end) if end and end > 0 else -1,
            video_fps=fps,
            feat_fps=eff_fps,
            n_frames=int(feats.shape[0]),
        )
        done += 1
        if done % 25 == 0:
            json.dump(index, open(index_path, "w"))
            print(f"{done} done, {failed} failed, {time.time() - t0:.0f}s", flush=True)
    json.dump(index, open(index_path, "w"), indent=0)
    print(f"[extract] {done} new, {failed} failed, {len(index)} total in index", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

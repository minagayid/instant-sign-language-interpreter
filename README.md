# Instant Sign-Language Interpreter

A research-to-deployment starter for **video-based ASL gloss recognition**. It now includes a temporal Transformer/LSTM pipeline for WLASL isolated-word clips, a continuous sliding-window decoder, an explicit A–Z alphabet scaffold, and the original static image demo.

> **Scope matters:** WLASL is an isolated word-level recognition dataset, not a complete continuous ASL-to-English translation corpus. This repository provides the architecture and runnable training/inference path; it does not honestly claim a complete IRL translator until trained and evaluated on signer-disjoint, consented, continuous data with non-manual markers and language modeling.

## Capabilities

- **Temporal Transformer or LSTM:** MobileNetV3 frame encoder followed by a temporal model over 16–32 frames.
- **WLASL metadata pipeline:** fetches official metadata and creates a local manifest without redistributing videos.
- **Continuous baseline decoding:** overlapping video windows, confidence filtering, and repeated-gloss collapse.
- **Full alphabet registry:** A–Z scaffold for licensed alphabet data. `J` and `Z` require motion-aware clips.
- **Deployment:** FastAPI `/predict-video` and `/translate-video`; Streamlit video UI; Docker image.
- **Original static mode:** Sign Language Digits Dataset and ImageFolder training remain supported.

## Install and prepare

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev,ui]'

# WLASL metadata only; read C-UDA first and obtain clips through the official process.
python scripts/download_wlasl.py --subset 2000
# Put licensed/local clips in data/wlasl/videos/<video_id>.mp4
```

## Train temporal WLASL model

```bash
python scripts/train_video.py \
  --manifest data/wlasl/manifest_wlasl2000.jsonl \
  --videos data/wlasl/videos \
  --architecture transformer \
  --frames 16 \
  --output artifacts/wlasl_transformer.pt
```

Use `--architecture lstm` for the LSTM alternative. For a quick pipeline smoke test, use a small local subset with `--limit-classes 100`; do not interpret that as production quality.

## Train A–Z alphabet model

```bash
python scripts/prepare_alphabet.py
# Populate data/asl-alphabet/A ... data/asl-alphabet/Z with licensed images.
python scripts/train.py --data-dir data/asl-alphabet --epochs 8 --output artifacts/asl_alphabet.pt
```

For true fingerspelling, collect/obtain short videos and train the temporal model; static A–Z images are insufficient for `J` and `Z`.

## Run

```bash
# Video API (set VIDEO_MODEL to your trained checkpoint)
VIDEO_MODEL=artifacts/wlasl_transformer.pt uvicorn signlang.api:app --host 0.0.0.0 --port 8000
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict-video -F video=@clip.mp4
curl -X POST http://localhost:8000/translate-video -F video=@clip.mp4

# UI
VIDEO_MODEL=artifacts/wlasl_transformer.pt streamlit run app.py
```

`/predict-video` returns one WLASL gloss for an isolated clip. `/translate-video` applies overlapping windows and returns a decoded gloss stream. This is a baseline segmentation/decoding strategy—not a sentence-level ASL grammar translator.

## Production completion checklist

1. Obtain permissions and comply with WLASL C-UDA; add consented continuous ASL data for deployment.
2. Add hand, face, and body-pose streams; WLASL RGB alone misses important non-manual markers.
3. Replace isolated-gloss windows with continuous boundary detection and a sequence-to-sequence/CTC model trained on continuous sign-language translation data.
4. Add signer-disjoint, geography/dialect-aware evaluation: gloss accuracy/top-k, segmentation F1, WER/CER, latency, calibration, and subgroup performance.
5. Add human-in-the-loop correction, abstention, and monitoring for domain shift.
6. Do not use as the sole channel for emergency, medical, legal, employment, or other high-stakes communication.

## Sources

- [Official WLASL repository and C-UDA notice](https://github.com/dxli94/WLASL)
- [WLASL project page](https://dxli94.github.io/WLASL/)
- [WLASL paper](https://arxiv.org/abs/1910.11006)

Code is MIT licensed. Dataset and model terms remain those of their upstream sources.

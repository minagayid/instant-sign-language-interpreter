# Dataset and licensing

## WLASL

The video pipeline targets [WLASL](https://github.com/dxli94/WLASL), a word-level ASL recognition dataset with 2,000 glosses and metadata for isolated clips. The official repository reports that WLASL is licensed under the **Computational Use of Data Agreement (C-UDA)** and is intended for academic/computational use only; it prohibits commercial usage. Read and accept the official C-UDA before downloading or training: the project does not redistribute WLASL videos.

```bash
python scripts/download_wlasl.py --subset 2000
# Download/prepare clips according to the official WLASL start kit.
# Put local clips at data/wlasl/videos/<video_id>.mp4
python scripts/train_video.py \
  --manifest data/wlasl/manifest_wlasl2000.jsonl \
  --videos data/wlasl/videos \
  --output artifacts/wlasl_transformer.pt
```

WLASL metadata includes `gloss`, `video_id`, `split`, `signer_id`, `frame_start`, `frame_end`, `bbox`, and `url`. The training script uses the supplied gloss segment boundaries and local clips. Use signer-disjoint evaluation; do not randomly mix clips from the same signer across train and validation.

## ASL alphabet

WLASL is **not** an alphabet/fingerspelling dataset. To train A–Z, use a licensed alphabet dataset or collect consented videos/images, then create the class scaffold:

```bash
python scripts/prepare_alphabet.py --output data/asl-alphabet
# Add licensed images in data/asl-alphabet/A ... data/asl-alphabet/Z
python scripts/train.py --data-dir data/asl-alphabet --epochs 8 --output artifacts/asl_alphabet.pt
```

Letters `J` and `Z` are dynamic signs; a static image classifier cannot represent them faithfully. Use short alphabet videos with the temporal trainer for those letters and for robust fingerspelling.

## Existing digit dataset

The original static digit dataset remains documented in the root README. Dataset terms remain those of each upstream source; the code license does not grant rights to dataset media.

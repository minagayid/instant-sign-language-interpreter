from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from PIL import Image

from signlang.inference import SignPredictor
from signlang.video_inference import get_video_predictor

st.set_page_config(page_title="Instant Sign Interpreter", page_icon="✋", layout="centered")
st.title("Instant Sign-Language Interpreter")
st.caption("Video mode uses a temporal model for WLASL glosses; image mode is a static-sign demo.")

video_predictor = get_video_predictor()
video = st.file_uploader("Upload an ASL video", type=["mp4", "mov", "avi"])
if video:
    if video_predictor is None:
        st.warning("No temporal checkpoint found. Download WLASL metadata, place licensed clips locally, then run scripts/train_video.py.")
    else:
        suffix = Path(video.name).suffix or ".mp4"
        path = Path("/tmp") / f"sign-upload{suffix}"; path.write_bytes(video.getbuffer())
        if st.button("Translate video"):
            result = video_predictor.translate_file(path)
            st.metric("Decoded gloss stream", result["text"] or "(no confident gloss)")
            st.json(result)

st.divider(); st.subheader("Static image mode")
checkpoint = Path(os.getenv("SIGN_MODEL", "artifacts/sign_digits.pt"))
if not checkpoint.exists():
    st.info("No static model found. Train the digit/alphabet image model first.")
else:
    predictor = SignPredictor(checkpoint)
    image = st.camera_input("Show one static hand sign")
    if image:
        result = predictor.predict(Image.open(image))
        st.metric("Prediction", result["label"], f"{result['confidence']:.1%} confidence")

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from PIL import Image

from signlang.inference import SignPredictor

st.set_page_config(page_title="Instant Sign Interpreter", page_icon="✋", layout="centered")
st.title("Instant Sign-Language Interpreter")
st.caption("Static sign recognition demo — default model recognizes digits 0–9.")
checkpoint = Path(os.getenv("SIGN_MODEL", "artifacts/sign_digits.pt"))
if not checkpoint.exists():
    st.warning("No trained model found. Run the dataset download and training commands in README.md.")
    st.stop()
@st.cache_resource
def load():
    return SignPredictor(checkpoint)
predictor = load()
image = st.camera_input("Show one hand sign to the camera")
if image:
    result = predictor.predict(Image.open(image))
    st.metric("Prediction", result["label"], f"{result['confidence']:.1%} confidence")
    st.info("For reliable communication, verify low-confidence predictions with a human interpreter.")

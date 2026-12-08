    
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from streamlit_drawable_canvas import st_canvas

from preprocess import preprocess

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
RESULTS_FILE = ROOT / "results.json"

EMNIST_LABELS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"

st.set_page_config(page_title="Handwriting Recognizer", page_icon="✏️", layout="wide")


@st.cache_resource(show_spinner="Loading digit models...")
def load_digit_models() -> dict[str, tf.keras.Model]:
    return {
        "CNN": tf.keras.models.load_model(MODELS_DIR / "cnn.keras"),
        "Dense network": tf.keras.models.load_model(MODELS_DIR / "dense.keras"),
    }


@st.cache_resource(show_spinner="Loading EMNIST model...")
def load_letter_model() -> tf.keras.Model:
    return tf.keras.models.load_model(MODELS_DIR / "emnist_cnn.keras")


def render_sidebar() -> None:
    with st.sidebar:
        st.header("About")
        st.write("**Digits (0–9):** Dense network and CNN trained on MNIST.")
        st.write(
            "**Letters + digits (47 classes):** CNN trained on EMNIST Balanced "
            "(digits, uppercase letters, and merged lowercase forms)."
        )
        st.divider()
        st.subheader("Evaluated test accuracy")
        if not RESULTS_FILE.is_file():
            st.caption("No `results.json` found yet.")
            return
        try:
            results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            st.warning("Unable to parse `results.json`.")
            return

        if isinstance(results, dict) and results:
            for name, entry in results.items():
                if isinstance(entry, dict) and "test_accuracy" in entry:
                    st.write(f"**{name}:** {float(entry['test_accuracy']) * 100:.2f}%")
        else:
            st.caption("No model metrics recorded yet.")


def main() -> None:
    st.title("Handwriting Recognizer")
    st.caption("Draw a single digit or character on the canvas.")
    render_sidebar()

    has_digits = (MODELS_DIR / "cnn.keras").is_file() and (MODELS_DIR / "dense.keras").is_file()
    has_letters = (MODELS_DIR / "emnist_cnn.keras").is_file()

    modes: list[str] = []
    if has_digits:
        modes.append("Digits (0-9)")
    if has_letters:
        modes.append("Letters + digits")

    if not modes:
        st.error(
            "No trained models found in `models/`. Run `python train_digits.py` "
            "and/or `python train_letters.py` first."
        )
        st.stop()

    selected_mode = st.radio("Recognition mode", modes, horizontal=True)
    letters_mode = selected_mode == "Letters + digits"

    left, right = st.columns([1, 2], gap="large")
    with left:
        brush_size = st.slider("Brush size", min_value=10, max_value=30, value=18)
        canvas = st_canvas(
            stroke_width=brush_size,
            stroke_color="#FFFFFF",
            background_color="#000000",
            width=280,
            height=280,
            drawing_mode="freedraw",
            update_streamlit=True,
            return_image_data=True,
            key="canvas",
        )
        st.caption("Click the trash icon below the canvas to clear.")

    raw_img = canvas.image_data if canvas is not None else None
    processed = preprocess(raw_img, mode="emnist" if letters_mode else "mnist")

    with right:
        if processed is None:
            st.info("Draw a character to view live predictions.")
            return

        batch = processed.reshape(1, 28, 28, 1).astype(np.float32)
        preview = np.kron(processed, np.ones((5, 5), dtype=np.float32))

        if letters_mode:
            model = load_letter_model()
            probs = model(batch, training=False).numpy()[0]
            if len(probs) != len(EMNIST_LABELS):
                st.error(
                    f"Model outputs {len(probs)} classes, expected {len(EMNIST_LABELS)}. "
                    "Re-run `python train_letters.py`."
                )
                return

            top5_idx = np.argsort(probs)[::-1][:5]
            best_idx = int(top5_idx[0])
            best_conf = float(probs[best_idx])

            c_img, c_pred = st.columns([1, 2])
            with c_img:
                st.markdown("**Preprocessed (28×28)**")
                st.image(preview, width=140, clamp=True)
                st.caption("Box-centered (24 px max)")
            with c_pred:
                st.markdown("**Top prediction**")
                st.markdown(
                    f"<div style='font-size:68px;font-weight:700;line-height:1.05'>"
                    f"{EMNIST_LABELS[best_idx]}</div>",
                    unsafe_allow_html=True,
                )
                st.caption(f"Confidence: {best_conf:.1%}")
                if best_conf < 0.50:
                    st.warning("Low confidence — try drawing bolder or clearer.")
                st.bar_chart(
                    pd.DataFrame(
                        {"Probability": probs[top5_idx]},
                        index=[EMNIST_LABELS[int(i)] for i in top5_idx],
                    ),
                    height=220,
                )
        else:
            digit_models = load_digit_models()
            cols = st.columns(len(digit_models) + 1)

            with cols[0]:
                st.markdown("**Preprocessed (28×28)**")
                st.image(preview, width=140, clamp=True)
                st.caption("Mass-centered (20 px max)")

            for col, (name, model) in zip(cols[1:], digit_models.items()):
                probs = model(batch, training=False).numpy()[0]
                pred = int(np.argmax(probs))
                conf = float(probs[pred])
                with col:
                    st.markdown(f"**{name}**")
                    st.markdown(
                        f"<div style='font-size:64px;font-weight:700;line-height:1.05'>"
                        f"{pred}</div>",
                        unsafe_allow_html=True,
                    )
                    st.caption(f"Confidence: {conf:.1%}")
                    if conf < 0.50:
                        st.warning("Low confidence")
                    st.bar_chart(
                        pd.DataFrame(
                            {"Probability": probs},
                            index=[str(i) for i in range(10)],
                        ),
                        height=220,
                    )


if __name__ == "__main__":
    main()

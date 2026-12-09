"""Streamlit app for live digit (0-9) and EMNIST character (47-class) recognition."""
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

DIGIT_CLASSES = 10
EMNIST_LABELS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"

st.set_page_config(
    page_title="Handwriting Recognizer",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp {
            background-color: #0b0f17;
            color: #e6edf7;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1360px;
        }
        [data-testid="stSidebar"] {
            background-color: #0e131d;
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }
        .panel-card {
            background: #121824;
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 1rem;
        }
        .panel-title {
            font-size: 1.15rem;
            font-weight: 700;
            margin: 0 0 0.85rem 0;
            color: #f1f5f9;
        }
        .section-label {
            font-size: 0.85rem;
            font-weight: 600;
            color: #cbd5e1;
            margin-bottom: 0.4rem;
        }
        .benchmark-row {
            margin-bottom: 0.9rem;
        }
        .benchmark-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            font-size: 0.9rem;
            font-weight: 600;
            color: #e2e8f0;
        }
        .acc-pill {
            background: rgba(16, 185, 129, 0.16);
            color: #34d399;
            border: 1px solid rgba(52, 211, 153, 0.35);
            border-radius: 6px;
            padding: 0.1rem 0.45rem;
            font-size: 0.8rem;
            font-weight: 700;
            white-space: nowrap;
        }
        .params-sub {
            font-size: 0.78rem;
            color: #94a3b8;
            margin: 0.15rem 0 0.35rem 0;
        }
        .bar-track {
            width: 100%;
            height: 6px;
            background: rgba(148, 163, 184, 0.16);
            border-radius: 999px;
            overflow: hidden;
        }
        .bar-fill-green {
            height: 100%;
            background: linear-gradient(90deg, #2563eb, #10b981);
            border-radius: 999px;
        }
        .bar-fill-blue {
            height: 100%;
            background: linear-gradient(90deg, #3b82f6, #06b6d4);
            border-radius: 999px;
        }
        .top-pred-box {
            background: #172030;
            border: 1px solid rgba(96, 165, 250, 0.25);
            border-radius: 12px;
            padding: 1rem 1.1rem;
            text-align: center;
        }
        .top-pred-kicker {
            font-size: 0.82rem;
            color: #94a3b8;
            font-weight: 600;
        }
        .top-pred-char {
            font-size: 3.4rem;
            font-weight: 800;
            line-height: 1.1;
            color: #ffffff;
            margin: 0.2rem 0 0.45rem 0;
        }
        .conf-badge {
            display: inline-block;
            background: rgba(20, 184, 166, 0.18);
            color: #2dd4bf;
            border: 1px solid rgba(45, 212, 191, 0.35);
            border-radius: 999px;
            padding: 0.15rem 0.65rem;
            font-size: 0.8rem;
            font-weight: 700;
        }
        .conf-badge-low {
            background: rgba(245, 158, 11, 0.18);
            color: #fbbf24;
            border: 1px solid rgba(251, 191, 36, 0.35);
        }
        .top-pred-model {
            font-size: 0.78rem;
            color: #94a3b8;
            margin-top: 0.5rem;
        }
        .prob-row {
            margin-bottom: 0.55rem;
        }
        .prob-meta {
            display: flex;
            justify-content: space-between;
            font-size: 0.84rem;
            margin-bottom: 0.2rem;
        }
        .prob-label {
            font-weight: 600;
            color: #e2e8f0;
        }
        .prob-val {
            color: #cbd5e1;
            font-variant-numeric: tabular-nums;
        }
        .secondary-model-card {
            background: #101622;
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 10px;
            padding: 0.75rem 0.95rem;
            margin-top: 0.85rem;
        }
        .github-link {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            color: #cbd5e1;
            text-decoration: none;
            font-size: 0.88rem;
            font-weight: 500;
            padding: 0.35rem 0.65rem;
            border-radius: 8px;
            border: 1px solid rgba(148, 163, 184, 0.2);
            background: rgba(255, 255, 255, 0.03);
        }
        .github-link:hover {
            color: #ffffff;
            border-color: rgba(148, 163, 184, 0.4);
        }
        div[data-testid="stRadio"] > div {
            gap: 0.4rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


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
                    acc = float(entry["test_accuracy"]) * 100
                    params = entry.get("parameters")
                    suffix = f" ({int(params):,} params)" if isinstance(params, (int, float)) else ""
                    st.write(f"**{name}:** {acc:.2f}%{suffix}")
        else:
            st.caption("No model metrics recorded yet.")


def render_prediction_card(label: str, confidence: float, low_conf_text: str) -> None:
    st.markdown(
        f"""
        <div class="pred-card">
            <div class="pred-meta">Top prediction</div>
            <div class="pred-glyph">{label}</div>
            <div class="pred-meta">Confidence: {confidence:.1%}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if confidence < 0.50:
        st.warning(low_conf_text)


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
                render_prediction_card(
                    EMNIST_LABELS[best_idx],
                    best_conf,
                    "Low confidence — try drawing bolder or clearer.",
                )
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
                if len(probs) != DIGIT_CLASSES:
                    st.error(
                        f"{name} outputs {len(probs)} classes, expected {DIGIT_CLASSES}. "
                        "Re-run `python train_digits.py`."
                    )
                    return
                pred = int(np.argmax(probs))
                conf = float(probs[pred])
                with col:
                    st.markdown(f"**{name}**")
                    render_prediction_card(str(pred), conf, "Low confidence")
                    st.bar_chart(
                        pd.DataFrame(
                            {"Probability": probs},
                            index=[str(i) for i in range(DIGIT_CLASSES)],
                        ),
                        height=220,
                    )


if __name__ == "__main__":
    main()
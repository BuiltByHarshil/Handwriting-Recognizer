"""Streamlit app for live digit (0-9) and EMNIST character (47-class) recognition."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from streamlit_drawable_canvas import st_canvas

from preprocess import preprocess

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
RESULTS_FILE = ROOT / "results.json"

DIGIT_CLASSES = 10
EMNIST_LABELS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"
GITHUB_URL = ""  # Optional: set your repo URL, e.g. "https://github.com/username/repo"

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


def render_top_bar() -> None:
    title_col, link_col = st.columns([5, 1], vertical_alignment="center")
    with title_col:
        st.markdown(
            "<h1 style='margin:0;font-size:2rem;font-weight:750;letter-spacing:-0.02em;'>"
            "Handwriting Recognizer</h1>",
            unsafe_allow_html=True,
        )
    with link_col:
        if GITHUB_URL:
            st.markdown(
                f"<div style='text-align:right;'>"
                f"<a class='github-link' href='{GITHUB_URL}' target='_blank'>GitHub Repository</a>"
                f"</div>",
                unsafe_allow_html=True,
            )


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="panel-card">
                <div class="panel-title">About</div>
                <p style="font-size:0.86rem;color:#cbd5e1;margin:0 0 0.7rem 0;line-height:1.45;">
                    <strong style="color:#f8fafc;">Digits (0–9):</strong> Dense network and CNN trained on MNIST.
                </p>
                <p style="font-size:0.86rem;color:#cbd5e1;margin:0;line-height:1.45;">
                    <strong style="color:#f8fafc;">Letters + digits (47 classes):</strong> CNN trained on EMNIST Balanced
                    (digits, uppercase letters, and merged lowercase forms).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="panel-card"><div class="panel-title">Model Benchmarks</div>', unsafe_allow_html=True)
        if not RESULTS_FILE.is_file():
            st.caption("No `results.json` found yet.")
            st.markdown("</div>", unsafe_allow_html=True)
            return

        try:
            results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            st.warning("Unable to parse `results.json`.")
            st.markdown("</div>", unsafe_allow_html=True)
            return

        if isinstance(results, dict) and results:
            for name, entry in results.items():
                if isinstance(entry, dict) and "test_accuracy" in entry:
                    acc_pct = float(entry["test_accuracy"]) * 100.0
                    bar_w = max(0.0, min(100.0, acc_pct))
                    params = entry.get("parameters")
                    params_html = (
                        f"<div class='params-sub'>({int(params):,} params)</div>"
                        if isinstance(params, (int, float))
                        else "<div class='params-sub'></div>"
                    )
                    st.markdown(
                        f"""
                        <div class="benchmark-row">
                            <div class="benchmark-header">
                                <span>{name}</span>
                                <span class="acc-pill">{acc_pct:.2f}%</span>
                            </div>
                            {params_html}
                            <div class="bar-track">
                                <div class="bar-fill-green" style="width:{bar_w:.1f}%;"></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        else:
            st.caption("No model metrics recorded yet.")
        st.markdown("</div>", unsafe_allow_html=True)


def render_prob_bars(labels: list[str], probs: np.ndarray, max_rows: int | None = None) -> None:
    order = np.argsort(probs)[::-1]
    if max_rows is not None:
        order = order[:max_rows]

    st.markdown('<div class="section-label">Probability distribution</div>', unsafe_allow_html=True)
    for idx in order:
        i = int(idx)
        pct = float(probs[i]) * 100.0
        width = max(0.0, min(100.0, pct))
        st.markdown(
            f"""
            <div class="prob-row">
                <div class="prob-meta">
                    <span class="prob-label">{labels[i]}</span>
                    <span class="prob-val">{pct:.1f}%</span>
                </div>
                <div class="bar-track">
                    <div class="bar-fill-blue" style="width:{width:.1f}%;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_top_card(label: str, confidence: float, model_name: str) -> None:
    low_conf = confidence < 0.50
    badge_cls = "conf-badge conf-badge-low" if low_conf else "conf-badge"
    st.markdown(
        f"""
        <div class="top-pred-box">
            <div class="top-pred-kicker">Top Prediction</div>
            <div class="top-pred-char">{label}</div>
            <span class="{badge_cls}">{confidence * 100:.1f}% confident</span>
            <div class="top-pred-model">Model: {model_name}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if low_conf:
        st.warning("Low confidence — try drawing bolder or clearer.")


def main() -> None:
    st.session_state.setdefault("canvas_key_id", 0)

    render_top_bar()
    render_sidebar()

    has_digits = (MODELS_DIR / "cnn.keras").is_file() and (MODELS_DIR / "dense.keras").is_file()
    has_letters = (MODELS_DIR / "emnist_cnn.keras").is_file()

    modes: list[str] = []
    if has_digits:
        modes.append("Digits (0-9)")
    if has_letters:
        modes.append("Letters + digits (47 classes)")

    if not modes:
        st.error(
            "No trained models found in `models/`. Run `python train_digits.py` "
            "and/or `python train_letters.py` first."
        )
        st.stop()

    left, right = st.columns([1.05, 1.35], gap="large")

    with left:
        st.markdown('<div class="panel-card"><div class="panel-title">Draw Here</div>', unsafe_allow_html=True)

        selected_mode = st.radio("Recognition mode", modes, horizontal=True)
        letters_mode = selected_mode.startswith("Letters")

        slider_col, val_col = st.columns([4, 1], vertical_alignment="bottom")
        with slider_col:
            brush_size = st.slider("Brush size", min_value=10, max_value=30, value=18)
        with val_col:
            st.markdown(
                f"<div style='text-align:right;background:#1e293b;border:1px solid rgba(148,163,184,0.25);"
                f"border-radius:8px;padding:0.3rem 0.5rem;font-size:0.85rem;font-weight:600;margin-bottom:0.65rem;'>"
                f"{brush_size}px</div>",
                unsafe_allow_html=True,
            )

        canvas = st_canvas(
            stroke_width=brush_size,
            stroke_color="#FFFFFF",
            background_color="#000000",
            width=280,
            height=280,
            drawing_mode="freedraw",
            update_streamlit=True,
            return_image_data=True,
            key=f"canvas_{st.session_state['canvas_key_id']}",
        )

        btn_clear, btn_reset = st.columns([2, 1])
        with btn_clear:
            if st.button("Clear Canvas", use_container_width=True):
                st.session_state["canvas_key_id"] += 1
                st.rerun()
        with btn_reset:
            if st.button("Reset", use_container_width=True):
                st.session_state["canvas_key_id"] += 1
                st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)

    raw_img = canvas.image_data if canvas is not None else None
    processed = preprocess(raw_img, mode="emnist" if letters_mode else "mnist")

    with right:
        st.markdown(
            '<div class="panel-card"><div class="panel-title">Real-time Predictions</div>',
            unsafe_allow_html=True,
        )

        if processed is None:
            st.info("Draw a single digit or character on the canvas to see live predictions.")
            st.markdown("</div>", unsafe_allow_html=True)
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
                st.markdown("</div>", unsafe_allow_html=True)
                return

            best_idx = int(np.argmax(probs))
            best_conf = float(probs[best_idx])

            top_left, top_right = st.columns([1, 1.2], gap="medium", vertical_alignment="center")
            with top_left:
                st.markdown('<div class="section-label">Preprocessed Input</div>', unsafe_allow_html=True)
                st.image(preview, width=140, clamp=True)
                st.caption("28×28\nBox-centered (EMNIST)")
            with top_right:
                render_top_card(EMNIST_LABELS[best_idx], best_conf, "EMNIST CNN")

            st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
            render_prob_bars(list(EMNIST_LABELS), probs, max_rows=6)
        else:
            digit_models = load_digit_models()
            cnn_model = digit_models["CNN"]
            cnn_probs = cnn_model(batch, training=False).numpy()[0]
            if len(cnn_probs) != DIGIT_CLASSES:
                st.error(
                    f"CNN outputs {len(cnn_probs)} classes, expected {DIGIT_CLASSES}. "
                    "Re-run `python train_digits.py`."
                )
                st.markdown("</div>", unsafe_allow_html=True)
                return

            cnn_pred = int(np.argmax(cnn_probs))
            cnn_conf = float(cnn_probs[cnn_pred])

            top_left, top_right = st.columns([1, 1.2], gap="medium", vertical_alignment="center")
            with top_left:
                st.markdown('<div class="section-label">Preprocessed Input</div>', unsafe_allow_html=True)
                st.image(preview, width=140, clamp=True)
                st.caption("28×28\nMass-centered (MNIST)")
            with top_right:
                render_top_card(str(cnn_pred), cnn_conf, "CNN")

            st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
            render_prob_bars([str(i) for i in range(DIGIT_CLASSES)], cnn_probs, max_rows=5)

            dense_model = digit_models.get("Dense network")
            if dense_model is not None:
                dense_probs = dense_model(batch, training=False).numpy()[0]
                if len(dense_probs) == DIGIT_CLASSES:
                    dense_pred = int(np.argmax(dense_probs))
                    dense_conf = float(dense_probs[dense_pred]) * 100.0
                    st.markdown(
                        f"""
                        <div class="secondary-model-card">
                            <div style="font-weight:700;font-size:0.95rem;color:#f1f5f9;">Dense Network</div>
                            <div style="font-size:0.86rem;color:#cbd5e1;margin-top:0.2rem;">
                                <strong>{dense_pred}</strong> ({dense_conf:.1f}% confident)
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
"""Convert a drawing canvas image into a 28x28 normalized model input."""
from __future__ import annotations

import numpy as np
from PIL import Image


def shift_image(image: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift a 2D array by (dy, dx) with zero-padding and no wrap-around."""
    shifted = np.zeros_like(image)
    height, width = image.shape

    src_y0 = max(0, -dy)
    src_y1 = height - max(0, dy)
    src_x0 = max(0, -dx)
    src_x1 = width - max(0, dx)

    dst_y0 = max(0, dy)
    dst_x0 = max(0, dx)

    patch = image[src_y0:src_y1, src_x0:src_x1]
    shifted[dst_y0 : dst_y0 + patch.shape[0], dst_x0 : dst_x0 + patch.shape[1]] = patch
    return shifted


def preprocess(canvas_img: np.ndarray | None, mode: str = "mnist") -> np.ndarray | None:
    """
    Convert an RGBA canvas array (white strokes on black/transparent) into a
    (28, 28) float32 array in [0.0, 1.0], or return None if empty.

    - mode='mnist': scale longest side to 20 px and align center of mass to (13.5, 13.5).
    - mode='emnist': scale longest side to 24 px and center by bounding box.
    """
    if canvas_img is None:
        return None
    if mode not in {"mnist", "emnist"}:
        raise ValueError("mode must be 'mnist' or 'emnist'")

    arr = np.asarray(canvas_img)
    if arr.ndim != 3 or arr.shape[2] < 4:
        return None

    rgba = arr.astype(np.float32)
    alpha = np.clip(rgba[..., 3] / 255.0, 0.0, 1.0)
    gray = rgba[..., :3].mean(axis=2) * alpha

    if gray.size == 0 or float(gray.max()) < 20.0:
        return None

    threshold = max(5.0, 0.15 * float(gray.max()))
    ys, xs = np.where(gray > threshold)
    if len(xs) == 0:
        return None

    cropped = gray[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    if cropped.size == 0:
        return None

    target_size = 20 if mode == "mnist" else 24
    height, width = cropped.shape
    scale = target_size / float(max(height, width))
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))

    pil_cropped = Image.fromarray(np.clip(cropped, 0, 255).astype(np.uint8))
    resized = pil_cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)
    small = np.asarray(resized, dtype=np.float32)

    canvas_28 = np.zeros((28, 28), dtype=np.float32)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas_28[top : top + new_h, left : left + new_w] = small

    if mode == "mnist":
        total = float(canvas_28.sum())
        if total > 0.0:
            rows, cols = np.indices(canvas_28.shape, dtype=np.float32)
            cy = float((rows * canvas_28).sum() / total)
            cx = float((cols * canvas_28).sum() / total)
            dy = int(round(13.5 - cy))
            dx = int(round(13.5 - cx))
            canvas_28 = shift_image(canvas_28, dy, dx)

    return np.clip(canvas_28 / 255.0, 0.0, 1.0).astype(np.float32)

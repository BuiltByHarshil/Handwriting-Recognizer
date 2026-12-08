"""Train a CNN on EMNIST Balanced (47 classes: digits + letters)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow_datasets as tfds
from tensorflow import keras
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
RESULTS_FILE = ROOT / "results.json"

# Standard EMNIST Balanced 47-class ordering:
# 0-9: '0'..'9', 10-35: 'A'..'Z', 36-46: merged lowercase characters
EMNIST_BALANCED_LABELS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"
NUM_CLASSES = len(EMNIST_BALANCED_LABELS)

EPOCHS = 14
BATCH_SIZE = 128
SEED = 42


def load_results() -> dict:
    if not RESULTS_FILE.exists():
        return {}
    try:
        data = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError) as exc:
        raise RuntimeError(f"Failed to read {RESULTS_FILE}: {exc}") from exc


def save_results(results: dict) -> None:
    RESULTS_FILE.write_text(json.dumps(results, indent=2), encoding="utf-8")


def collect_split(dataset) -> tuple[np.ndarray, np.ndarray]:
    imgs, lbls = [], []
    for img_batch, lbl_batch in tfds.as_numpy(dataset.batch(2048)):
        imgs.append(img_batch)
        lbls.append(lbl_batch)
    return np.concatenate(imgs, axis=0), np.concatenate(lbls, axis=0)


def load_emnist_balanced(seed: int = SEED):
    builder = tfds.builder("emnist/balanced")
    builder.download_and_prepare()

    label_names = list(builder.info.features["label"].names)
    if len(label_names) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} EMNIST Balanced labels, got {len(label_names)}."
        )

    train_ds = builder.as_dataset(split="train", as_supervised=True)
    test_ds = builder.as_dataset(split="test", as_supervised=True)

    x_train, y_train = collect_split(train_ds)
    x_test, y_test = collect_split(test_ds)

    # EMNIST images in TFDS are transposed relative to upright viewing.
    x_train = (np.transpose(x_train, (0, 2, 1, 3)).astype(np.float32)) / 255.0
    x_test = (np.transpose(x_test, (0, 2, 1, 3)).astype(np.float32)) / 255.0
    y_train = np.asarray(y_train, dtype=np.int64)
    y_test = np.asarray(y_test, dtype=np.int64)

    if x_train.shape[1:] != (28, 28, 1) or x_test.shape[1:] != (28, 28, 1):
        raise ValueError(f"Unexpected shapes: {x_train.shape}, {x_test.shape}")
    if y_train.min() < 0 or y_test.min() < 0 or max(y_train.max(), y_test.max()) >= NUM_CLASSES:
        raise ValueError("Label indices out of range for 47-class EMNIST Balanced.")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x_train))
    return (x_train[perm], y_train[perm]), (x_test, y_test)


def build_letter_cnn() -> keras.Model:
    augmentation = keras.Sequential(
        [
            layers.RandomRotation(0.05, fill_mode="constant"),
            layers.RandomZoom(0.08, fill_mode="constant"),
            layers.RandomTranslation(0.06, 0.06, fill_mode="constant"),
        ],
        name="emnist_augmentation",
    )
    return keras.Sequential(
        [
            keras.Input(shape=(28, 28, 1)),
            augmentation,
            layers.Conv2D(32, 3, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Conv2D(32, 3, activation="relu"),
            layers.MaxPooling2D(),
            layers.Dropout(0.25),
            layers.Conv2D(64, 3, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Conv2D(64, 3, activation="relu"),
            layers.MaxPooling2D(),
            layers.Dropout(0.25),
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.35),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ],
        name="emnist_balanced_cnn",
    )


def save_sample_grid(images: np.ndarray, labels: np.ndarray) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, axes = plt.subplots(5, 5, figsize=(6.5, 6.5))
    for idx, ax in enumerate(axes.flat):
        lbl_idx = int(labels[idx])
        char = EMNIST_BALANCED_LABELS[lbl_idx]
        ax.imshow(images[idx].squeeze(), cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(f"{char} ({lbl_idx})", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    out_path = ROOT / "emnist_sample_check.png"
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"Saved orientation & label check image to {out_path}")


def main() -> None:
    keras.utils.set_random_seed(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    (x_train, y_train), (x_test, y_test) = load_emnist_balanced(SEED)
    save_sample_grid(x_train, y_train)

    model = build_letter_cnn()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=1, min_lr=1e-5, verbose=0
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=3,
            restore_best_weights=True,
        ),
    ]
    model.fit(
        x_train,
        y_train,
        validation_split=0.1,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=2,
    )

    _, test_acc = model.evaluate(x_test, y_test, verbose=0)
    model_path = MODELS_DIR / "emnist_cnn.keras"
    model.save(model_path)
    print(f"EMNIST Balanced test accuracy: {test_acc:.4f} | Saved to {model_path}")

    results = load_results()
    results["Letters + digits CNN"] = {
        "test_accuracy": round(float(test_acc), 4),
        "parameters": int(model.count_params()),
        "epochs": EPOCHS,
        "classes": NUM_CLASSES,
        "dataset": "EMNIST Balanced",
    }
    save_results(results)


if __name__ == "__main__":
    main()

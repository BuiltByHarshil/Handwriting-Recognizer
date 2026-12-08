"""Train MNIST digit models (Dense network + CNN) and merge metrics into results.json."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
RESULTS_FILE = ROOT / "results.json"

EPOCHS_DENSE = 6
EPOCHS_CNN = 10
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


def load_mnist_data(seed: int = SEED):
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = (x_train.astype(np.float32) / 255.0)[..., np.newaxis]
    x_test = (x_test.astype(np.float32) / 255.0)[..., np.newaxis]

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x_train))
    return (x_train[perm], y_train[perm]), (x_test, y_test)


def build_dense_model() -> keras.Model:
    return keras.Sequential(
        [
            keras.Input(shape=(28, 28, 1)),
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(128, activation="relu"),
            layers.Dense(10, activation="softmax"),
        ],
        name="dense_digits",
    )


def build_cnn_model() -> keras.Model:
    augmentation = keras.Sequential(
        [
            layers.RandomRotation(0.08, fill_mode="constant"),
            layers.RandomZoom(0.10, fill_mode="constant"),
            layers.RandomTranslation(0.08, 0.08, fill_mode="constant"),
        ],
        name="digit_augmentation",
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
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.35),
            layers.Dense(10, activation="softmax"),
        ],
        name="cnn_digits",
    )


def fit_and_eval(model: keras.Model, data, epochs: int) -> float:
    (x_train, y_train), (x_test, y_test) = data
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
        epochs=epochs,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=2,
    )
    _, test_acc = model.evaluate(x_test, y_test, verbose=0)
    return float(test_acc)


def main() -> None:
    keras.utils.set_random_seed(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    data = load_mnist_data(SEED)
    results = load_results()

    specs = [
        ("Dense network", "dense.keras", build_dense_model(), EPOCHS_DENSE),
        ("CNN", "cnn.keras", build_cnn_model(), EPOCHS_CNN),
    ]

    for display_name, filename, model, epochs in specs:
        print(f"\n--- Training {display_name} ---")
        acc = fit_and_eval(model, data, epochs)
        model.save(MODELS_DIR / filename)
        print(f"{display_name} test accuracy: {acc:.4f}")
        results[display_name] = {
            "test_accuracy": round(acc, 4),
            "parameters": int(model.count_params()),
            "epochs": epochs,
            "classes": 10,
            "dataset": "MNIST",
        }

    save_results(results)
    print(f"Saved digit models to {MODELS_DIR} and updated {RESULTS_FILE}.")


if __name__ == "__main__":
    main()

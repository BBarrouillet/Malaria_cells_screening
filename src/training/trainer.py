"""Train a malaria-detection model and save it to disk.

Features:
    - 80/20 train/validation split (configurable),
    - one-hot label encoding,
    - optional ``ImageDataGenerator`` augmentation,
    - ``EarlyStopping`` + ``ReduceLROnPlateau`` callbacks,
    - saves the trained model in Keras ``.keras`` format and the training
      history as a sidecar JSON.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from malaria_detection.data.loader import Dataset, LoadedSplit, load_dataset
from malaria_detection.data.preprocessing import (
    build_augmenter,
    encode_labels,
    rgb_to_hsv,
)
from malaria_detection.models.factory import default_input_shape, get_model
from malaria_detection.utils.config import PipelineConfig
from malaria_detection.utils.logging import get_logger

logger = get_logger("malaria_detection.training")


@dataclass
class TrainResult:
    """Result returned by ``train_model``."""
    model_path: Path                  # path where the trained model was saved
    history_path: Path                # path to the saved history JSON
    history: dict[str, list[float]]   # training history per epoch
    test_accuracy: float | None       # accuracy on the test split, if available
    test_loss: float | None           # loss on the test split, if available


def _set_seeds(seed: int) -> None:
    """Seed Python, NumPy and TensorFlow for reproducible training runs."""
    import os

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    # Lazy import — keeps utils importable without TF.
    import tensorflow as tf

    tf.random.set_seed(seed)


def _build_callbacks(cfg: PipelineConfig) -> list:
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

    return [
        EarlyStopping(
            monitor="val_loss",
            patience=cfg.early_stopping_patience,
            restore_best_weights=True,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=cfg.reduce_lr_factor,
            patience=cfg.reduce_lr_patience,
            min_lr=cfg.min_lr,
        ),
    ]


def _split_train_val(
    images: np.ndarray,
    labels: np.ndarray,
    val_split: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified train/val split via sklearn."""
    from sklearn.model_selection import train_test_split

    return train_test_split(
        images,
        labels,
        test_size=val_split,
        random_state=seed,
        stratify=labels if labels.ndim == 1 else None,
    )


def _resolve_input_shape(cfg: PipelineConfig, model_name: str) -> tuple[int, int, int]:
    """Pick the input shape based on config, falling back to the architecture default."""
    default = default_input_shape(model_name)
    # If the user explicitly set img_size, honor it; otherwise use the
    # architecture's standard shape (Model 6 needs 128x128).
    if cfg.img_size == 64 and default[0] != 64:
        return default
    return (cfg.img_size, cfg.img_size, 3)


def train_model(
    config: PipelineConfig,
    dataset: Dataset | None = None,
    output_dir: str | Path | None = None,
) -> TrainResult:
    """Train a model end-to-end and save the result to disk.

    Args:
        config: Pipeline configuration (see :class:`PipelineConfig`).
        dataset: Pre-loaded dataset. If None, will be loaded from ``config.data_dir``.
        output_dir: Override for the directory where artifacts are saved.
            Defaults to ``config.output_dir``.

    Returns:
        :class:`TrainResult` containing the saved model path and training history.
    """
    _set_seeds(config.seed)

    if dataset is None:
        dataset = load_dataset(config.data_dir, img_size=config.img_size)

    train_split: LoadedSplit = dataset.train
    test_split: LoadedSplit = dataset.test

    train_images = train_split.images
    train_labels = train_split.labels

    # HSV conversion for Model 4 (or whenever the user explicitly requests HSV)
    if config.color_space.lower() == "hsv":
        logger.info("Converting training images to HSV color space")
        train_images = rgb_to_hsv(train_images)

    # One-hot encode for categorical_crossentropy
    train_labels_enc = encode_labels(train_labels)

    # Build model. Input shape is resolved against the config and model defaults.
    input_shape = _resolve_input_shape(config, config.model)
    if input_shape[0] != train_images.shape[1] or input_shape[1] != train_images.shape[2]:
        raise ValueError(
            f"Model '{config.model}' expects input shape {input_shape} but the "
            f"training images are {train_images.shape[1:]}. "
            f"Re-load the dataset at img_size={input_shape[0]} or pick a different model."
        )

    logger.info("Building model '%s' with input shape %s", config.model, input_shape)
    model = get_model(config.model, input_shape=input_shape, compile_model=True)
    model.summary(print_fn=lambda line: logger.info(line))

    # Split train/val
    X_train, X_val, y_train, y_val = _split_train_val(
        train_images, train_labels_enc, val_split=config.val_split, seed=config.seed,
    )
    logger.info("Train batch: %d, val batch: %d", len(X_train), len(X_val))

    callbacks = _build_callbacks(config)

    # Fit — with or without augmentation
    if config.use_augmentation:
        logger.info("Training with on-the-fly ImageDataGenerator augmentation")
        datagen = build_augmenter(config.augmentation)
        history = model.fit(
            datagen.flow(X_train, y_train, batch_size=config.batch_size, seed=config.seed),
            epochs=config.epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=2,
        )
    else:
        logger.info("Training without augmentation")
        history = model.fit(
            X_train, y_train,
            epochs=config.epochs,
            batch_size=config.batch_size,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=2,
        )

    # Evaluate on test split (if any test images are available)
    test_loss: float | None = None
    test_accuracy: float | None = None
    if len(test_split) > 0:
        test_images = test_split.images
        if config.color_space.lower() == "hsv":
            test_images = rgb_to_hsv(test_images)
        test_labels_enc = encode_labels(test_split.labels)
        logger.info("Evaluating on test split (%d images)", len(test_split))
        loss_acc = model.evaluate(test_images, test_labels_enc, verbose=0)
        test_loss, test_accuracy = float(loss_acc[0]), float(loss_acc[1])
        logger.info("Test loss=%.4f, test accuracy=%.4f", test_loss, test_accuracy)

    # Save artifacts
    out_dir = Path(output_dir or config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"{config.model}.keras"
    history_path = out_dir / f"{config.model}_history.json"

    logger.info("Saving model to %s", model_path)
    model.save(model_path)

    payload: dict[str, Any] = {
        "model": config.model,
        "config": config.to_dict(),
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        "test_accuracy": test_accuracy,
        "test_loss": test_loss,
    }
    history_path.write_text(json.dumps(payload, indent=2))
    logger.info("Saved training history to %s", history_path)

    return TrainResult(
        model_path=model_path,
        history_path=history_path,
        history=payload["history"],
        test_accuracy=test_accuracy,
        test_loss=test_loss,
    )

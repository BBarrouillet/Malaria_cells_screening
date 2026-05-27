"""Preprocessing utilities: label encoding, augmentation, color conversion."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def encode_labels(labels: np.ndarray, num_classes: int = 2) -> np.ndarray:
    """One-hot encode integer class labels.

    The models in this package use ``softmax`` outputs with
    ``categorical_crossentropy``, so labels must be one-hot encoded.
    """
    labels = np.asarray(labels, dtype=np.int64)
    if labels.ndim != 1:
        raise ValueError(f"Expected 1-D labels, got shape {labels.shape}")
    if (labels < 0).any() or (labels >= num_classes).any():
        raise ValueError(
            f"Label values out of range [0, {num_classes - 1}]; "
            f"got min={labels.min()}, max={labels.max()}"
        )
    eye = np.eye(num_classes, dtype=np.float32)
    return eye[labels]


def rgb_to_hsv(images: np.ndarray) -> np.ndarray:
    """Convert a batch of RGB images in [0, 1] to HSV in [0, 1]."""
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(
            f"Expected images shape (N, H, W, 3); got {images.shape}"
        )
    out = np.empty_like(images)
    for i in range(images.shape[0]):
        # cv2 expects uint8 or float32; convert from [0,1] float to uint8 for stable HSV
        as_uint8 = (images[i] * 255.0).astype(np.uint8)
        hsv = cv2.cvtColor(as_uint8, cv2.COLOR_RGB2HSV)
        out[i] = hsv.astype(np.float32) / 255.0
    return out


def build_augmenter(augmentation: dict[str, Any] | None = None):
    """Build a Keras ``ImageDataGenerator`` for training-time augmentation.

    Defaults: rotation_range=40, width/height shifts=0.2,
    horizontal+vertical flip, zoom_range=0.2, fill_mode='nearest'.
    """
    # Imported lazily so that ``import malaria_detection`` does not pull TF
    # into the process unless the user actually trains a model.
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    params = {
        "rotation_range": 40,
        "width_shift_range": 0.2,
        "height_shift_range": 0.2,
        "horizontal_flip": True,
        "vertical_flip": True,
        "zoom_range": 0.2,
        "fill_mode": "nearest",
    }
    if augmentation:
        params.update(augmentation)
    return ImageDataGenerator(**params)

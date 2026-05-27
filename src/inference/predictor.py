"""Run inference with a saved model on a folder of PNG images.

Two flavors are supported:

* ``predict_folder`` — point at a *flat* folder of PNGs and get back a list
  of (path, predicted_class, confidence) rows. Use this for batch scoring of
  unseen cells.
* ``predict_images`` — pass in a NumPy array directly. Use this when you have
  pre-loaded images in memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from malaria_detection.data.loader import (
    CLASS_NAMES,
    LoadedSplit,
    load_image_folder,
)
from malaria_detection.data.preprocessing import rgb_to_hsv
from malaria_detection.utils.logging import get_logger

logger = get_logger("malaria_detection.inference")


@dataclass(frozen=True)
class PredictionResult:
    """A single prediction row."""
    file_path: Path
    predicted_class: str        # one of CLASS_NAMES
    predicted_index: int        # 0 = uninfected, 1 = parasitized
    confidence: float           # softmax probability of the predicted class
    probabilities: dict[str, float]   # per-class softmax probabilities


def load_saved_model(model_path: str | Path):
    """Load a saved Keras model from disk.

    Supports both the newer ``.keras`` and the legacy ``.h5`` formats.
    """
    from tensorflow.keras.models import load_model

    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    logger.info("Loading model from %s", path)
    return load_model(path)


def _input_image_size(model) -> int:
    """Pull (H,W) from the model's input shape — expects square inputs."""
    shape = model.input_shape  # (None, H, W, C) for image models
    if shape is None or len(shape) != 4:
        raise RuntimeError(
            f"Cannot infer image size from model.input_shape={shape}"
        )
    h, w = shape[1], shape[2]
    if h is None or w is None or h != w:
        raise RuntimeError(
            f"Model expects non-square or dynamic input ({h}x{w}); "
            f"this pipeline only supports square inputs."
        )
    return int(h)


def predict_images(
    model,
    images: np.ndarray,
    file_paths: Iterable[Path] | None = None,
    color_space: str = "rgb",
    batch_size: int = 64,
) -> list[PredictionResult]:
    """Predict on a batch of in-memory images.

    Images must be float32 in [0, 1] and shape ``(N, H, W, 3)`` matching the
    model's expected input.
    """
    if color_space.lower() == "hsv":
        images = rgb_to_hsv(images)

    probs = model.predict(images, batch_size=batch_size, verbose=0)
    preds = np.argmax(probs, axis=1)
    confidences = probs[np.arange(len(preds)), preds]

    if file_paths is None:
        paths = [Path(f"image_{i:05d}") for i in range(len(preds))]
    else:
        paths = list(file_paths)
        if len(paths) != len(preds):
            raise ValueError(
                f"file_paths length ({len(paths)}) must match images "
                f"length ({len(preds)})"
            )

    results: list[PredictionResult] = []
    for path, pred_idx, conf, prob_row in zip(paths, preds, confidences, probs):
        prob_dict = {CLASS_NAMES[i]: float(prob_row[i]) for i in range(len(CLASS_NAMES))}
        results.append(
            PredictionResult(
                file_path=Path(path),
                predicted_class=CLASS_NAMES[int(pred_idx)],
                predicted_index=int(pred_idx),
                confidence=float(conf),
                probabilities=prob_dict,
            )
        )
    return results


def predict_folder(
    model_path: str | Path,
    images_dir: str | Path,
    color_space: str = "rgb",
    batch_size: int = 64,
) -> list[PredictionResult]:
    """Run inference on every supported image file directly inside ``images_dir``.

    Args:
        model_path: Path to a saved ``.keras`` (or ``.h5``) model file.
        images_dir: Folder of PNG/JPG cell images. Subfolders are ignored.
        color_space: Set to ``"hsv"`` if the model was trained on HSV inputs
            (i.e. Model 4).
        batch_size: Inference batch size.

    Returns:
        A list of :class:`PredictionResult` rows, one per image, in the same
        order as the (sorted) files on disk.
    """
    model = load_saved_model(model_path)
    img_size = _input_image_size(model)

    loaded: LoadedSplit = load_image_folder(images_dir, img_size=img_size, label=None)
    logger.info(
        "Predicting on %d images from %s (model input %dx%d, color=%s)",
        len(loaded), images_dir, img_size, img_size, color_space,
    )

    return predict_images(
        model,
        images=loaded.images,
        file_paths=loaded.file_paths,
        color_space=color_space,
        batch_size=batch_size,
    )

"""Inference / prediction."""

from malaria_detection.inference.predictor import (
    PredictionResult,
    load_saved_model,
    predict_folder,
    predict_images,
)

__all__ = [
    "PredictionResult",
    "load_saved_model",
    "predict_folder",
    "predict_images",
]

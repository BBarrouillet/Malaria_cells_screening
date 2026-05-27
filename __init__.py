"""Malaria detection pipeline.

A Keras/TensorFlow pipeline for classifying red blood cell images as
parasitized (infected with Plasmodium) or uninfected.

Public API:
    load_dataset:        Load images from a folder structure into arrays.
    get_model:           Build a model architecture by name.
    train_model:         Train a model and save it to disk.
    predict_folder:      Run inference on a directory of PNG images.
    evaluate_predictions: Compute accuracy / precision / recall / confusion matrix.
"""

from malaria_detection.data.loader import load_dataset
from malaria_detection.evaluation.metrics import evaluate_predictions
from malaria_detection.inference.predictor import predict_folder
from malaria_detection.models.factory import AVAILABLE_MODELS, get_model
from malaria_detection.training.trainer import train_model

__version__ = "0.1.0"
__all__ = [
    "AVAILABLE_MODELS",
    "evaluate_predictions",
    "get_model",
    "load_dataset",
    "predict_folder",
    "train_model",
]

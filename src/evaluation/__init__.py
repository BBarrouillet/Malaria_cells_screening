"""Evaluation utilities."""

from malaria_detection.evaluation.metrics import (
    EvaluationReport,
    evaluate_predictions,
    save_confusion_matrix_plot,
)

__all__ = [
    "EvaluationReport",
    "evaluate_predictions",
    "save_confusion_matrix_plot",
]

"""Evaluation metrics: accuracy, per-class precision/recall, confusion matrix."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from malaria_detection.data.loader import CLASS_NAMES


@dataclass
class EvaluationReport:
    """Container for evaluation results on a labeled set."""
    accuracy: float
    confusion_matrix: list[list[int]]
    classification_report: dict
    class_names: tuple[str, ...] = CLASS_NAMES

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_predictions(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
) -> EvaluationReport:
    """Compute accuracy, confusion matrix, and per-class precision/recall.

    Args:
        y_true: True class indices (0=uninfected, 1=parasitized).
        y_pred: Predicted class indices.
        class_names: Names for index labels in the classification report.

    Returns:
        An :class:`EvaluationReport`.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true shape {y_true.shape} != y_pred shape {y_pred.shape}"
        )

    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    report = classification_report(
        y_true, y_pred,
        labels=list(range(len(class_names))),
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    return EvaluationReport(
        accuracy=acc,
        confusion_matrix=cm.tolist(),
        classification_report=report,
        class_names=tuple(class_names),
    )


def save_confusion_matrix_plot(
    report: EvaluationReport,
    output_path: str | Path,
    title: str = "Confusion Matrix",
) -> Path:
    """Save a PNG heatmap of the confusion matrix.

    Matplotlib and seaborn are imported lazily so they aren't required for
    headless usage.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = np.asarray(report.confusion_matrix, dtype=int)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=report.class_names,
        yticklabels=report.class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path

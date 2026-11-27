"""Classification metrics for final held-out test evaluation."""

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)


def calculate_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]
) -> dict[str, Any]:
    """Calculate accuracy, macro/weighted metrics, and per-class report."""
    class_ids = list(range(len(labels)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(
                y_true, y_pred, labels=class_ids, average="macro", zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true, y_pred, labels=class_ids, average="macro", zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, labels=class_ids, average="macro", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(
                y_true, y_pred, labels=class_ids, average="weighted", zero_division=0
            )
        ),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=class_ids,
            target_names=labels,
            output_dict=True,
            zero_division=0,
        ),
    }

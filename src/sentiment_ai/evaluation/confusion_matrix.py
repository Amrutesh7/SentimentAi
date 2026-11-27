"""Confusion-matrix calculation and visualization."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix


def save_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, labels: list[str], output_path: str | Path
) -> list[list[int]]:
    """Save a labeled confusion-matrix image and return its count matrix."""
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    figure, axis = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=axis,
    )
    axis.set_xlabel("Predicted sentiment")
    axis.set_ylabel("True sentiment")
    axis.set_title("Held-out test confusion matrix")
    figure.tight_layout()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return matrix.tolist()

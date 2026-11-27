"""Compute balanced class weights from training labels only."""

from typing import Any

import numpy as np
from sklearn.utils.class_weight import compute_class_weight


def calculate_class_weights(labels: np.ndarray, num_classes: int) -> dict[int, float]:
    """Return inverse-frequency weights, requiring every configured class."""
    classes = np.arange(num_classes)
    present = np.unique(labels)
    if not np.array_equal(present, classes):
        raise ValueError(
            "Training split must contain examples from every sentiment class."
        )
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    return {int(class_id): float(weight) for class_id, weight in zip(classes, weights)}

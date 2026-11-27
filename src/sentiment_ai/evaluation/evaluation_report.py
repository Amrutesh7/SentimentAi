"""Evaluate a saved LSTM once on the held-out test partition."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from sentiment_ai.evaluation.confusion_matrix import save_confusion_matrix
from sentiment_ai.evaluation.metrics import calculate_metrics
from sentiment_ai.utils.config import PROJECT_ROOT

LOGGER = logging.getLogger(__name__)


def evaluate_model(model_path: str | Path | None = None) -> dict[str, Any]:
    """Generate metrics and plots from the unseen test set and training history."""
    model_file = (
        Path(model_path)
        if model_path
        else PROJECT_ROOT / "Artifacts" / "models" / "best_lstm.keras"
    )
    arrays_path = PROJECT_ROOT / "data" / "processed" / "dataset_sequences.npz"
    metadata_dir = PROJECT_ROOT / "Artifacts" / "metadata"
    labels_path = metadata_dir / "preprocessing.json"
    history_path = metadata_dir / "training_history.json"
    for required_path in (model_file, arrays_path, labels_path, history_path):
        if not required_path.is_file():
            raise FileNotFoundError(
                f"Required evaluation artifact not found: {required_path}"
            )

    metadata = json.loads(labels_path.read_text(encoding="utf-8"))
    labels = metadata["labels"]
    with np.load(arrays_path, allow_pickle=False) as arrays:
        x_test, y_test = arrays["x_test"], arrays["y_test"]
    model = tf.keras.models.load_model(model_file)
    probabilities = model.predict(x_test, verbose=0)
    predictions = probabilities.argmax(axis=1)
    metrics = calculate_metrics(y_test, predictions, labels)
    metrics["test_examples"] = int(len(y_test))
    metrics["confusion_matrix"] = save_confusion_matrix(
        y_test,
        predictions,
        labels,
        metadata_dir / "confusion_matrix.png",
    )

    history = json.loads(history_path.read_text(encoding="utf-8"))
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    accuracy_series = (
        ("accuracy", "Training accuracy"),
        ("val_accuracy", "Validation accuracy"),
    )
    for key, label in accuracy_series:
        if key in history:
            axes[0].plot(history[key], label=label)
    axes[0].set_title("Accuracy by epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    for key, label in (("loss", "Training loss"), ("val_loss", "Validation loss")):
        if key in history:
            axes[1].plot(history[key], label=label)
    axes[1].set_title("Loss by epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(metadata_dir / "training_history.png", dpi=160)
    plt.close(figure)

    report_path = metadata_dir / "metrics.json"
    report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    LOGGER.info("Test metrics saved to %s", report_path)
    return metrics

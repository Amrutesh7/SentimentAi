"""Reusable Keras training callbacks."""

from pathlib import Path
from typing import Any

import tensorflow as tf


def build_callbacks(
    callback_config: dict[str, Any], checkpoint_path: str | Path
) -> list[tf.keras.callbacks.Callback]:
    """Create configured early-stopping and best-model checkpoint callbacks."""
    callbacks: list[tf.keras.callbacks.Callback] = []
    early_stopping = callback_config.get("early_stopping", {})
    if early_stopping.get("enabled", True):
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor=early_stopping.get("monitor", "val_loss"),
                patience=int(early_stopping.get("patience", 3)),
                restore_best_weights=bool(
                    early_stopping.get("restore_best_weights", True)
                ),
            )
        )

    checkpoint = callback_config.get("model_checkpoint", {})
    if checkpoint.get("enabled", True):
        destination = Path(checkpoint_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        callbacks.append(
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(destination),
                monitor=checkpoint.get("monitor", "val_loss"),
                save_best_only=bool(checkpoint.get("save_best_only", True)),
                save_weights_only=False,
            )
        )
    return callbacks

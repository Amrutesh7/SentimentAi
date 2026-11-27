"""Model construction and compilation from project YAML settings."""

from typing import Any

import tensorflow as tf

from sentiment_ai.models.lstm_model import build_lstm_model


def create_model(
    model_config: dict[str, Any], training_config: dict[str, Any]
) -> tf.keras.Model:
    """Build and compile the configured LSTM sentiment classifier."""
    if str(model_config.get("architecture", "lstm")).lower() != "lstm":
        raise ValueError("SentimentAI's required model architecture is LSTM.")
    model = build_lstm_model(model_config)
    optimizer_name = str(training_config.get("optimizer", "adam")).lower()
    if optimizer_name != "adam":
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=float(training_config.get("learning_rate", 0.001))
    )
    model.compile(
        optimizer=optimizer,
        loss=str(training_config.get("loss", "sparse_categorical_crossentropy")),
        metrics=["accuracy"],
    )
    return model

"""TensorFlow/Keras LSTM architecture for three-class sentiment."""

from typing import Any

import tensorflow as tf


def build_lstm_model(config: dict[str, Any]) -> tf.keras.Model:
    """Create an uncompiled embedding-LSTM classifier from model settings."""
    required = {
        "vocabulary_size",
        "max_sequence_length",
        "embedding_dim",
        "lstm_units",
        "dense_units",
        "dropout",
        "num_classes",
    }
    missing = required.difference(config)
    if missing:
        raise ValueError(
            f"Model configuration is missing: {', '.join(sorted(missing))}"
        )
    if int(config["num_classes"]) != 3:
        raise ValueError("SentimentAI requires exactly three output classes.")
    for key in (
        "vocabulary_size",
        "max_sequence_length",
        "embedding_dim",
        "lstm_units",
        "dense_units",
    ):
        if int(config[key]) <= 0:
            raise ValueError(f"{key} must be greater than zero.")
    if int(config["vocabulary_size"]) < 3:
        raise ValueError("vocabulary_size must include padding, OOV, and a token.")
    if not 0.0 <= float(config["dropout"]) < 1.0:
        raise ValueError("dropout must be in the range [0, 1).")

    inputs = tf.keras.Input(shape=(int(config["max_sequence_length"]),), dtype="int32")
    embedded = tf.keras.layers.Embedding(
        input_dim=int(config["vocabulary_size"]),
        output_dim=int(config["embedding_dim"]),
        mask_zero=True,
        name="token_embedding",
    )(inputs)
    sequence = tf.keras.layers.LSTM(int(config["lstm_units"]), name="lstm")(embedded)
    dropped = tf.keras.layers.Dropout(float(config["dropout"]), name="dropout")(
        sequence
    )
    hidden = tf.keras.layers.Dense(
        int(config["dense_units"]), activation="relu", name="dense"
    )(dropped)
    outputs = tf.keras.layers.Dense(
        3, activation="softmax", name="sentiment_probabilities"
    )(hidden)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="sentimentai_lstm")

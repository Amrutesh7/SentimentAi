"""Offline training entry point for the SentimentAI LSTM model."""

from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from sentiment_ai.models.model_factory import create_model
from sentiment_ai.training.callbacks import build_callbacks
from sentiment_ai.training.class_weights import calculate_class_weights
from sentiment_ai.utils.config import PROJECT_ROOT, load_config
from sentiment_ai.utils.logging_config import configure_logging

LOGGER = logging.getLogger(__name__)


def train_model(
    data_config_path: str = "configs/data.yaml",
    model_config_path: str = "configs/model.yaml",
    training_config_path: str = "configs/training.yaml",
) -> dict[str, Any]:
    """Train the LSTM and checkpoint best weights from saved training arrays."""
    data_config = load_config(data_config_path)
    model_config = load_config(model_config_path)["model"]
    training_config = load_config(training_config_path)
    train_settings = training_config["training"]
    random_seed = int(train_settings.get("random_seed", 42))
    random.seed(random_seed)
    np.random.seed(random_seed)
    tf.keras.utils.set_random_seed(random_seed)

    processed_path = PROJECT_ROOT / "data" / "processed" / "dataset_sequences.npz"
    metadata_path = PROJECT_ROOT / "Artifacts" / "metadata" / "preprocessing.json"
    if not processed_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            "Prepared arrays and preprocessing metadata are required; "
            "run prepare_data.py first."
        )
    with np.load(processed_path, allow_pickle=False) as arrays:
        x_train, y_train = arrays["x_train"], arrays["y_train"]
        x_validation, y_validation = arrays["x_validation"], arrays["y_validation"]
    preprocessing_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    model_config["vocabulary_size"] = int(preprocessing_metadata["vocabulary_size"])
    model_config["max_sequence_length"] = int(
        preprocessing_metadata["max_sequence_length"]
    )
    if model_config["labels"] != preprocessing_metadata["labels"]:
        raise ValueError("Model and preprocessing label order must match exactly.")

    model = create_model(model_config, train_settings)
    checkpoint_path = PROJECT_ROOT / "Artifacts" / "models" / "best_lstm.keras"
    staging_path = PROJECT_ROOT / "Artifacts" / "models" / "best_lstm.staging.keras"
    callbacks = build_callbacks(training_config.get("callbacks", {}), staging_path)
    class_weights = None
    class_counts = np.bincount(y_train, minlength=int(model_config["num_classes"]))
    imbalance_ratio = float(class_counts.max() / class_counts.min())
    imbalance_threshold = float(
        train_settings.get("class_weight_imbalance_ratio", 1.5)
    )
    if imbalance_ratio >= imbalance_threshold:
        class_weights = calculate_class_weights(
            y_train, int(model_config["num_classes"])
        )
        LOGGER.info(
            "Using balanced class weights; training class ratio is %.2f",
            imbalance_ratio,
        )

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_validation, y_validation),
        epochs=int(train_settings.get("epochs", 10)),
        batch_size=int(train_settings.get("batch_size", 64)),
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=2,
    )
    if not staging_path.is_file():
        model.save(staging_path)
    os.replace(staging_path, checkpoint_path)
    history_path = PROJECT_ROOT / "Artifacts" / "metadata" / "training_history.json"
    history_path.write_text(
        json.dumps(history.history, indent=2), encoding="utf-8"
    )
    LOGGER.info("Best model saved to %s", checkpoint_path)
    return history.history


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--model-config", default="configs/model.yaml")
    parser.add_argument("--training-config", default="configs/training.yaml")
    arguments = parser.parse_args()
    configure_logging()
    train_model(
        arguments.data_config,
        arguments.model_config,
        arguments.training_config,
    )


if __name__ == "__main__":
    main()

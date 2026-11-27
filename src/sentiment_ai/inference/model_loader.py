"""Load the saved Keras model and preprocessing artifacts once."""

import json
from dataclasses import dataclass
from pathlib import Path

import tensorflow as tf

from sentiment_ai.preprocessing.tokenizer import VocabularyTokenizer
from sentiment_ai.utils.config import PROJECT_ROOT


@dataclass
class ModelArtifacts:
    """Model and metadata required by the inference service."""

    model: tf.keras.Model
    tokenizer: VocabularyTokenizer
    metadata: dict[str, object]


def load_model_artifacts(
    model_path: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
) -> ModelArtifacts:
    """Load trusted project artifacts and validate required preprocessing fields."""
    model_file = (
        Path(model_path)
        if model_path
        else PROJECT_ROOT / "Artifacts" / "models" / "best_lstm.keras"
    )
    tokenizer_file = (
        Path(tokenizer_path)
        if tokenizer_path
        else PROJECT_ROOT / "Artifacts" / "tokenizers" / "tokenizer.json"
    )
    metadata_file = (
        Path(metadata_path)
        if metadata_path
        else PROJECT_ROOT / "Artifacts" / "metadata" / "preprocessing.json"
    )
    missing = [
        path
        for path in (model_file, tokenizer_file, metadata_file)
        if not path.is_file()
    ]
    if missing:
        artifact_names = ", ".join(path.name for path in missing)
        raise FileNotFoundError(f"Missing model artifacts: {artifact_names}")

    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    required_fields = {
        "labels",
        "max_sequence_length",
        "padding",
        "truncating",
        "vocabulary_size",
    }
    absent = required_fields.difference(metadata)
    if absent:
        absent_fields = ", ".join(sorted(absent))
        raise ValueError(f"Preprocessing metadata is missing: {absent_fields}")
    tokenizer = VocabularyTokenizer.load(tokenizer_file)
    if tokenizer.vocabulary_size != int(metadata["vocabulary_size"]):
        raise ValueError(
            "Tokenizer vocabulary size does not match preprocessing metadata."
        )
    model = tf.keras.models.load_model(model_file)
    if model.output_shape[-1] != len(metadata["labels"]):
        raise ValueError(
            "Model output class count does not match preprocessing metadata."
        )
    if model.input_shape[-1] != int(metadata["max_sequence_length"]):
        raise ValueError("Model input length does not match preprocessing metadata.")
    return ModelArtifacts(model=model, tokenizer=tokenizer, metadata=metadata)

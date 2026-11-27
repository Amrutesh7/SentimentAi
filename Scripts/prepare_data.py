"""Validate, split, and vectorize training data without tokenizer leakage."""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np

from sentiment_ai.data.clean_data import clean_dataset
from sentiment_ai.data.load_data import load_dataset
from sentiment_ai.data.split_data import split_dataset
from sentiment_ai.data.validate_data import validate_dataset
from sentiment_ai.preprocessing.sequence_processor import pad_sequences
from sentiment_ai.preprocessing.text_cleaner import clean_text
from sentiment_ai.preprocessing.tokenizer import VocabularyTokenizer, tokenize
from sentiment_ai.utils.config import PROJECT_ROOT, load_config
from sentiment_ai.utils.logging_config import configure_logging

LOGGER = logging.getLogger(__name__)


def prepare_data(config_path: str = "configs/data.yaml") -> dict[str, object]:
    """Build fixed splits and train-only vocabulary artifacts."""
    config = load_config(config_path)
    dataset_config = config["dataset"]
    split_config = config["split"]
    preprocessing_config = config["preprocessing"]
    dataset_path = PROJECT_ROOT / dataset_config["path"]
    source = load_dataset(dataset_path, dataset_config.get("format", "auto"))
    validation_summary = validate_dataset(
        source,
        dataset_config["text_column"],
        dataset_config["label_column"],
        dataset_config["labels"],
        dataset_config.get("group_column"),
    )
    cleaned = clean_dataset(
        source,
        dataset_config["text_column"],
        dataset_config["label_column"],
        dataset_config["labels"],
        dataset_config.get("group_column"),
    )
    if cleaned.empty:
        raise ValueError("No valid labeled rows remain after cleaning.")

    lowercase = bool(preprocessing_config.get("lowercase", True))
    cleaned["review_text"] = cleaned["review_text"].map(
        lambda text: clean_text(text, lowercase=lowercase)
    )
    has_tokens = cleaned["review_text"].map(lambda text: bool(tokenize(text)))
    cleaned = cleaned.loc[has_tokens].reset_index(drop=True)
    if cleaned.empty:
        raise ValueError("No word tokens remain after text preprocessing.")
    train, validation, test = split_dataset(
        cleaned,
        train_size=float(split_config["train_size"]),
        validation_size=float(split_config["validation_size"]),
        test_size=float(split_config["test_size"]),
        random_state=int(split_config["random_state"]),
    )

    tokenizer = VocabularyTokenizer(int(preprocessing_config["max_vocab_size"]))
    tokenizer.fit(train["review_text"].tolist())
    max_length = int(preprocessing_config["max_sequence_length"])
    padding = str(preprocessing_config.get("padding", "post"))
    truncating = str(preprocessing_config.get("truncating", "post"))
    label_order = [str(label).casefold() for label in dataset_config["labels"]]

    def encode(frame):
        sequences = tokenizer.texts_to_sequences(frame["review_text"].tolist())
        x = pad_sequences(sequences, max_length, padding=padding, truncating=truncating)
        y = np.asarray(
            [label_order.index(label) for label in frame["sentiment"]],
            dtype=np.int32,
        )
        return x, y

    x_train, y_train = encode(train)
    x_validation, y_validation = encode(validation)
    x_test, y_test = encode(test)
    processed_dir = PROJECT_ROOT / "data" / "processed"
    tokenizer_dir = PROJECT_ROOT / "Artifacts" / "tokenizers"
    metadata_dir = PROJECT_ROOT / "Artifacts" / "metadata"
    processed_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        processed_dir / "dataset_sequences.npz",
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        x_test=x_test,
        y_test=y_test,
    )
    tokenizer.save(tokenizer_dir / "tokenizer.json")
    metadata = {
        "source_file": str(dataset_path.relative_to(PROJECT_ROOT)),
        "raw_quality_summary": validation_summary,
        "split_sizes": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "max_sequence_length": max_length,
        "lowercase": lowercase,
        "padding": padding,
        "truncating": truncating,
        "vocabulary_size": tokenizer.vocabulary_size,
        "labels": [label.title() for label in label_order],
        "random_state": int(split_config["random_state"]),
    }
    (metadata_dir / "preprocessing.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    LOGGER.info("Prepared train/validation/test arrays and training-only tokenizer")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/data.yaml", help="Path to data YAML config"
    )
    arguments = parser.parse_args()
    configure_logging()
    print(json.dumps(prepare_data(arguments.config), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Run initial dataset quality checks and save exploration outputs."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sentiment_ai.data.clean_data import clean_dataset
from sentiment_ai.data.load_data import load_dataset
from sentiment_ai.data.validate_data import validate_dataset
from sentiment_ai.utils.config import PROJECT_ROOT, load_config
from sentiment_ai.utils.logging_config import configure_logging

LOGGER = logging.getLogger(__name__)


def explore_dataset(config_path: str = "configs/data.yaml") -> dict[str, object]:
    """Load, inspect, clean, and summarize the configured dataset."""
    config = load_config(config_path)
    dataset_config = config["dataset"]
    dataset_path = PROJECT_ROOT / dataset_config["path"]
    dataframe = load_dataset(dataset_path, dataset_config.get("format", "auto"))
    quality = validate_dataset(
        dataframe,
        dataset_config["text_column"],
        dataset_config["label_column"],
        dataset_config["labels"],
        dataset_config.get("group_column"),
    )
    cleaned = clean_dataset(
        dataframe,
        dataset_config["text_column"],
        dataset_config["label_column"],
        dataset_config["labels"],
        dataset_config.get("group_column"),
    )
    if cleaned.empty:
        raise ValueError(
            "No valid rows remain after cleaning; check configured labels "
            "and columns."
        )

    lengths = cleaned["review_text"].str.split().str.len()
    summary: dict[str, object] = {
        "source_file": str(dataset_path.relative_to(PROJECT_ROOT)),
        "rows_before_cleaning": quality["rows"],
        "rows_after_cleaning": int(len(cleaned)),
        "removed_rows": int(quality["rows"]) - int(len(cleaned)),
        "quality_checks": quality,
        "class_counts": {
            str(label): int(count)
            for label, count in cleaned["sentiment"].value_counts().sort_index().items()
        },
        "review_length_words": {
            "mean": float(lengths.mean()),
            "median": float(lengths.median()),
            "minimum": int(lengths.min()),
            "maximum": int(lengths.max()),
        },
        "sample_sentences_by_class": {
            label: [text[:300] for text in class_frame["review_text"].head(2).tolist()]
            for label, class_frame in cleaned.groupby("sentiment", sort=True)
        },
    }

    output_dir = PROJECT_ROOT / "Artifacts" / "metadata"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "data_exploration.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(7, 4))
    sns.countplot(data=cleaned, x="sentiment", order=dataset_config["labels"])
    plt.title("Sentiment class distribution")
    plt.xlabel("Sentiment")
    plt.ylabel("Review sentences")
    plt.tight_layout()
    plt.savefig(output_dir / "class_distribution.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 4))
    sns.histplot(lengths, bins=40)
    plt.title("Review sentence length distribution")
    plt.xlabel("Words per sentence")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_dir / "review_length_distribution.png", dpi=160)
    plt.close()
    LOGGER.info("Dataset exploration saved under %s", output_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/data.yaml", help="Path to data YAML config"
    )
    arguments = parser.parse_args()
    configure_logging()
    summary = explore_dataset(arguments.config)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

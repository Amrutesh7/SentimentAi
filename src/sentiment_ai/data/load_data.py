"""Load review datasets from CSV or JSON Lines files."""

from pathlib import Path

import pandas as pd


def load_dataset(path: str | Path, file_format: str = "auto") -> pd.DataFrame:
    """Load a supported dataset file without silently changing its schema."""
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    selected_format = file_format.lower()
    if selected_format == "auto":
        suffix = dataset_path.suffix.lower()
        selected_format = (
            "jsonl" if suffix in {".jsonl", ".ndjson"} else suffix.lstrip(".")
        )
    if selected_format == "csv":
        return pd.read_csv(dataset_path)
    if selected_format in {"jsonl", "ndjson"}:
        return pd.read_json(dataset_path, lines=True)
    raise ValueError("Unsupported dataset format. Use 'csv' or 'jsonl'.")

"""Schema and basic quality validation for review datasets."""

from collections.abc import Sequence

import pandas as pd


def validate_dataset(
    dataframe: pd.DataFrame,
    text_column: str,
    label_column: str,
    allowed_labels: Sequence[str],
    group_column: str | None = None,
) -> dict[str, object]:
    """Validate configured columns and summarize data quality issues.

    Missing values and labels outside ``allowed_labels`` are counted here and
    removed by ``clean_dataset``. Configured columns and non-empty data are required.
    """
    required_columns = [text_column, label_column]
    if group_column is not None:
        required_columns.append(group_column)
    missing_columns = [
        column for column in required_columns if column not in dataframe.columns
    ]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if dataframe.empty:
        raise ValueError("Dataset contains no rows.")

    accepted_labels = {label.casefold() for label in allowed_labels}
    labels = dataframe[label_column].astype("string").str.strip().str.casefold()
    normalized_text = (
        dataframe[text_column].dropna().astype(str).str.strip().str.casefold()
    )
    label_frame = pd.DataFrame(
        {
            "text": dataframe[text_column].astype("string").str.strip().str.casefold(),
            "label": labels,
        }
    ).dropna()
    conflicting_duplicate_text = int(
        (label_frame.groupby("text")["label"].nunique() > 1).sum()
    )
    return {
        "rows": int(len(dataframe)),
        "missing_text": int(dataframe[text_column].isna().sum()),
        "blank_text": int(
            dataframe[text_column].astype("string").str.strip().eq("").sum()
        ),
        "missing_label": int(dataframe[label_column].isna().sum()),
        "missing_group": int(dataframe[group_column].isna().sum())
        if group_column is not None
        else 0,
        "unsupported_label": int(
            (labels.notna() & ~labels.isin(accepted_labels)).sum()
        ),
        "duplicate_text": int(normalized_text.duplicated().sum()),
        "conflicting_duplicate_text": conflicting_duplicate_text,
        "label_counts_including_invalid": {
            str(label): int(count)
            for label, count in dataframe[label_column]
            .value_counts(dropna=False)
            .items()
        },
    }

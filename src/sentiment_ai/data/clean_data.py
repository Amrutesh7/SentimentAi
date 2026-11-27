"""Remove invalid review rows and standardize the dataset column names."""

from collections.abc import Sequence

import pandas as pd


def clean_dataset(
    dataframe: pd.DataFrame,
    text_column: str,
    label_column: str,
    allowed_labels: Sequence[str],
    group_column: str | None = None,
) -> pd.DataFrame:
    """Return non-empty, labeled, de-duplicated rows as review_text/sentiment."""
    accepted_labels = {label.casefold() for label in allowed_labels}
    source_columns = [text_column, label_column]
    if group_column is not None:
        if group_column not in dataframe.columns:
            raise ValueError(f"Configured group column not found: {group_column}")
        source_columns.append(group_column)
    cleaned = dataframe[source_columns].copy()
    cleaned = cleaned.rename(
        columns={text_column: "review_text", label_column: "sentiment"}
    )
    if group_column is not None:
        cleaned = cleaned.rename(columns={group_column: "group_id"})
    cleaned["review_text"] = cleaned["review_text"].astype("string").str.strip()
    cleaned["sentiment"] = (
        cleaned["sentiment"].astype("string").str.strip().str.casefold()
    )
    valid = (
        cleaned["review_text"].notna()
        & cleaned["review_text"].ne("")
        & cleaned["sentiment"].isin(accepted_labels)
    )
    if group_column is not None:
        valid &= cleaned["group_id"].notna()
    cleaned = cleaned.loc[valid].copy()
    cleaned["_normalized_text"] = cleaned["review_text"].str.casefold()
    label_counts = cleaned.groupby("_normalized_text")["sentiment"].nunique()
    conflicting_texts = label_counts.loc[lambda counts: counts > 1].index
    cleaned = cleaned.loc[~cleaned["_normalized_text"].isin(conflicting_texts)]
    cleaned = cleaned.drop_duplicates(subset="_normalized_text", keep="first")
    return cleaned.drop(columns="_normalized_text").reset_index(drop=True)

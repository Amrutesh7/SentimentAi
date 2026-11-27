"""Safe size, parse, and row-count validation for uploaded CSV batches."""

from io import BytesIO

import pandas as pd


def load_review_csv(contents: bytes, max_bytes: int, max_rows: int) -> pd.DataFrame:
    """Parse a bounded CSV upload and reject empty or oversized datasets."""
    if len(contents) > max_bytes:
        limit_mib = max_bytes / (1024 * 1024)
        raise ValueError(f"CSV exceeds the {limit_mib:g} MiB upload limit.")
    try:
        # Keep blank lines as rows so the selected review column validator can
        # report empty review text instead of misclassifying the upload as empty.
        dataframe = pd.read_csv(BytesIO(contents), skip_blank_lines=False)
    except (
        UnicodeDecodeError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        ValueError,
    ) as error:
        raise ValueError("Uploaded file is not a readable CSV.") from error
    if dataframe.empty:
        raise ValueError("CSV contains no review rows.")
    if len(dataframe) > max_rows:
        raise ValueError(f"CSV exceeds the {max_rows}-row limit.")
    if dataframe.shape[1] == 0:
        raise ValueError("CSV contains no columns.")
    return dataframe


def validate_review_column(dataframe: pd.DataFrame, column: str) -> pd.Series:
    """Return text values or reject missing/blank reviews in the chosen column."""
    if column not in dataframe.columns:
        raise ValueError(f"Review column not found: {column}")
    values = dataframe[column]
    invalid = values.isna() | values.astype(str).str.strip().eq("")
    if invalid.any():
        raise ValueError(f"{int(invalid.sum())} rows have empty review text.")
    return values.astype(str)

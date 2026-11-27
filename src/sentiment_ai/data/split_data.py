"""Create deterministic stratified train, validation, and test partitions."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedGroupKFold


def split_dataset(
    dataframe: pd.DataFrame,
    train_size: float = 0.8,
    validation_size: float = 0.1,
    test_size: float = 0.1,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split records stratified by sentiment, with no tokenizer fitting here."""
    if any(size <= 0 for size in (train_size, validation_size, test_size)):
        raise ValueError("All split sizes must be greater than zero.")
    if abs(train_size + validation_size + test_size - 1.0) > 1e-8:
        raise ValueError("train_size, validation_size, and test_size must sum to 1.")
    if not {"review_text", "sentiment"}.issubset(dataframe.columns):
        raise ValueError("Dataframe must contain review_text and sentiment columns.")

    if "group_id" in dataframe.columns:
        if not dataframe["group_id"].notna().all():
            raise ValueError("group_id cannot contain missing values.")
        equal_holdouts = abs(test_size - validation_size) <= 1e-8
        ten_percent_holdout = abs(test_size - 0.1) <= 1e-8
        if not (equal_holdouts and ten_percent_holdout):
            raise ValueError(
                "Group-aware splitting currently requires 80/10/10 proportions."
            )
        splitter = StratifiedGroupKFold(
            n_splits=10, shuffle=True, random_state=random_state
        )
        folds = [
            test_indices
            for _, test_indices in splitter.split(
                dataframe, dataframe["sentiment"], groups=dataframe["group_id"]
            )
        ]
        test_indices, validation_indices = folds[0], folds[1]
        train_indices = [
            index
            for fold_index, fold in enumerate(folds)
            if fold_index not in {0, 1}
            for index in fold
        ]
        train = dataframe.iloc[train_indices]
        validation = dataframe.iloc[validation_indices]
        test = dataframe.iloc[test_indices]
        return (
            train.reset_index(drop=True),
            validation.reset_index(drop=True),
            test.reset_index(drop=True),
        )

    train, remainder = train_test_split(
        dataframe,
        train_size=train_size,
        random_state=random_state,
        stratify=dataframe["sentiment"],
    )
    validation_fraction = validation_size / (validation_size + test_size)
    validation, test = train_test_split(
        remainder,
        train_size=validation_fraction,
        random_state=random_state,
        stratify=remainder["sentiment"],
    )
    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )

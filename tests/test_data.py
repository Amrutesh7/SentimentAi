import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from sentiment_ai.dashboard.components.csv_validation import (
    load_review_csv,
    validate_review_column,
)
from sentiment_ai.data.clean_data import clean_dataset
from sentiment_ai.data.load_data import load_dataset
from sentiment_ai.data.split_data import split_dataset
from sentiment_ai.data.validate_data import validate_dataset

LABELS = ["negative", "neutral", "positive"]


def test_load_csv_and_jsonl(tmp_path):
    csv_path = tmp_path / "reviews.csv"
    csv_path.write_text("text,label\nGreat,positive\n", encoding="utf-8")
    assert load_dataset(csv_path).loc[0, "label"] == "positive"
    jsonl_path = tmp_path / "reviews.jsonl"
    jsonl_path.write_text(
        '{"sentence":"Good","gold_label":"positive"}\n', encoding="utf-8"
    )
    assert load_dataset(jsonl_path).loc[0, "sentence"] == "Good"


def test_missing_dataset_file_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.csv")


def test_validation_reports_missing_values_and_unsupported_labels():
    frame = pd.DataFrame(
        {
            "text": ["good", None, "unclear"],
            "label": ["positive", "negative", "mixed"],
        }
    )
    report = validate_dataset(frame, "text", "label", LABELS)
    assert report["missing_text"] == 1
    assert report["unsupported_label"] == 1


def test_validation_accepts_and_reports_configured_group_column():
    frame = pd.DataFrame(
        {
            "text": ["great", "good"],
            "label": ["positive", "positive"],
            "review_id": [101, None],
        }
    )

    report = validate_dataset(frame, "text", "label", LABELS, "review_id")

    assert report["missing_group"] == 1


def test_validation_rejects_missing_configured_group_column():
    frame = pd.DataFrame({"text": ["great"], "label": ["positive"]})

    with pytest.raises(ValueError, match="review_id"):
        validate_dataset(frame, "text", "label", LABELS, "review_id")


def test_cleaning_drops_invalid_duplicate_and_conflicting_rows():
    frame = pd.DataFrame(
        {
            "text": ["Great", " great ", "Mixed", "Conflict", " conflict ", "  "],
            "label": [
                "positive",
                "positive",
                "mixed",
                "negative",
                "positive",
                "neutral",
            ],
        }
    )
    cleaned = clean_dataset(frame, "text", "label", LABELS)
    assert cleaned[["review_text", "sentiment"]].to_dict("records") == [
        {"review_text": "Great", "sentiment": "positive"}
    ]


def test_split_is_stratified_and_reproducible():
    frame = pd.DataFrame(
        {
            "review_text": [
                f"review {label} {index}"
                for label in LABELS
                for index in range(30)
            ],
            "sentiment": [label for label in LABELS for _ in range(30)],
        }
    )
    first = split_dataset(frame, random_state=7)
    second = split_dataset(frame, random_state=7)
    assert [len(part) for part in first] == [72, 9, 9]
    assert first[0].equals(second[0])
    assert first[2]["sentiment"].value_counts().nunique() == 1


def test_group_split_keeps_sentences_from_same_review_together():
    frame = pd.DataFrame(
        [
            {
                "review_text": f"review {group} sentiment {label}",
                "sentiment": label,
                "group_id": group,
            }
            for group in range(30)
            for label in LABELS
        ]
    )
    train, validation, test = split_dataset(frame, random_state=7)
    groups = [set(part["group_id"]) for part in (train, validation, test)]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert [len(part) for part in (train, validation, test)] == [72, 9, 9]


def test_csv_upload_rejects_bad_size_rows_and_blank_text():
    valid = load_review_csv(b"review,other\ngreat,1\n", max_bytes=100, max_rows=2)
    assert validate_review_column(valid, "review").tolist() == ["great"]
    with pytest.raises(ValueError, match="MiB"):
        load_review_csv(b"x" * 10, max_bytes=2, max_rows=2)
    with pytest.raises(ValueError, match="row limit"):
        load_review_csv(b"review\na\nb\n", max_bytes=100, max_rows=1)
    blank = load_review_csv(b"review\n \n", max_bytes=100, max_rows=2)
    with pytest.raises(ValueError, match="empty review"):
        validate_review_column(blank, "review")


def test_validation_rejects_missing_columns():
    with pytest.raises(ValueError, match="missing required columns"):
        validate_dataset(pd.DataFrame({"other": ["text"]}), "text", "label", LABELS)

"""Pydantic request and response models for the sentiment API."""

from pydantic import BaseModel, ConfigDict, Field, field_validator

from sentiment_ai.utils.config import load_config

_API_CONFIG = load_config("configs/data.yaml")["api"]
_MAX_TEXT_LENGTH = int(_API_CONFIG["max_text_length"])
_MAX_BATCH_SIZE = int(_API_CONFIG["max_batch_size"])


class PredictionRequest(BaseModel):
    """Single review prediction request."""

    text: str = Field(min_length=1, max_length=_MAX_TEXT_LENGTH)

    @field_validator("text")
    @classmethod
    def reject_whitespace_only(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must contain non-whitespace characters")
        return value


class BatchPredictionRequest(BaseModel):
    """Batch review prediction request."""

    texts: list[str] = Field(min_length=1, max_length=_MAX_BATCH_SIZE)

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, values: list[str]) -> list[str]:
        if any(not value.strip() for value in values):
            raise ValueError("each text must contain non-whitespace characters")
        return values


class Probabilities(BaseModel):
    """Probability scores for the three ordered sentiment classes."""

    negative: float = Field(ge=0, le=1, alias="Negative")
    neutral: float = Field(ge=0, le=1, alias="Neutral")
    positive: float = Field(ge=0, le=1, alias="Positive")

    model_config = ConfigDict(populate_by_name=True)


class PredictionResponse(BaseModel):
    """One standardized prediction response."""

    text: str
    sentiment: str
    confidence: float = Field(ge=0, le=1)
    probabilities: Probabilities


class BatchPredictionResponse(BaseModel):
    """Batch response with predictions in request order."""

    count: int
    predictions: list[PredictionResponse]

"""FastAPI endpoints for status, model metadata, and predictions."""

from typing import Any

from fastapi import APIRouter, HTTPException, Request, status

from sentiment_ai.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    PredictionRequest,
    PredictionResponse,
)
from sentiment_ai.inference.predictor import Predictor

router = APIRouter()


def _predictor(request: Request) -> Predictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Prediction model is not available. Train it and install the artifacts."
            ),
        )
    return predictor


@router.get("/")
def root() -> dict[str, str]:
    """Return basic application information."""
    return {
        "name": "SentimentAI",
        "description": "Three-class review sentiment analysis",
    }


@router.get("/health")
def health(request: Request) -> dict[str, str]:
    """Report service readiness."""
    if getattr(request.app.state, "predictor", None) is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded.")
    return {"status": "ok", "model": "ready"}


@router.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request) -> dict[str, Any]:
    """Return sentiment and probabilities for one review."""
    try:
        return _predictor(request).predict(payload.text)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(
    payload: BatchPredictionRequest, request: Request
) -> dict[str, Any]:
    """Return predictions for a bounded list of reviews."""
    try:
        predictions = _predictor(request).predict_batch(payload.texts)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"count": len(predictions), "predictions": predictions}


@router.get("/model/info")
def model_info(request: Request) -> dict[str, Any]:
    """Return non-sensitive model and preprocessing metadata."""
    predictor = _predictor(request)
    return {
        "architecture": predictor.metadata.get("architecture", "lstm"),
        "labels": predictor.labels,
        "max_sequence_length": predictor.max_length,
        "vocabulary_size": predictor.tokenizer.vocabulary_size,
    }

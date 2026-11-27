from contextlib import asynccontextmanager

import pytest

pytest.importorskip("tensorflow")
from fastapi.testclient import TestClient

from sentiment_ai.api.main import app


@asynccontextmanager
async def _test_lifespan(application):
    """Avoid loading the multi-megabyte production model in route unit tests."""
    application.state.predictor = None
    yield


@pytest.fixture(autouse=True)
def use_test_lifespan(monkeypatch):
    monkeypatch.setattr(app.router, "lifespan_context", _test_lifespan)


class FakePredictor:
    labels = ["Negative", "Neutral", "Positive"]
    max_length = 5
    metadata = {"architecture": "lstm"}
    tokenizer = type("Tokenizer", (), {"vocabulary_size": 10})()

    def predict(self, text):
        return {
            "text": text,
            "sentiment": "Positive",
            "confidence": 0.8,
            "probabilities": {"Negative": 0.1, "Neutral": 0.1, "Positive": 0.8},
        }

    def predict_batch(self, texts):
        return [self.predict(text) for text in texts]


def test_api_root_health_single_and_batch():
    with TestClient(app) as client:
        app.state.predictor = FakePredictor()
        assert client.get("/").status_code == 200
        assert client.get("/health").json()["status"] == "ok"
        single = client.post("/predict", json={"text": "Great service"})
        assert single.status_code == 200
        assert single.json()["probabilities"]["Positive"] == pytest.approx(0.8)
        batch = client.post("/predict/batch", json={"texts": ["Great", "Fine"]})
        assert batch.status_code == 200
        assert batch.json()["count"] == 2


def test_api_rejects_empty_input():
    with TestClient(app) as client:
        app.state.predictor = FakePredictor()
        assert client.post("/predict", json={"text": "  "}).status_code == 422
        assert client.post("/predict/batch", json={"texts": []}).status_code == 422


def test_api_reports_not_ready_without_model():
    with TestClient(app) as client:
        app.state.predictor = None
        assert client.get("/health").status_code == 503
        assert client.post("/predict", json={"text": "A review"}).status_code == 503

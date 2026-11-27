"""FastAPI application setup and one-time inference artifact loading."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI

from sentiment_ai.api.routes import router
from sentiment_ai.inference.model_loader import load_model_artifacts
from sentiment_ai.inference.predictor import Predictor
from sentiment_ai.utils.logging_config import configure_logging

LOGGER = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load artifacts once at startup; keep status endpoints available if absent."""
    configure_logging()
    try:
        app.state.predictor = Predictor(load_model_artifacts())
        LOGGER.info("Sentiment model and preprocessing artifacts loaded")
    # Keep status endpoints available for unreadable or corrupt artifacts.
    except Exception as error:
        app.state.predictor = None
        LOGGER.exception("Prediction artifacts are unavailable: %s", error)
    yield


app = FastAPI(
    title="SentimentAI API",
    description="Three-class sentiment analysis for customer review text.",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)

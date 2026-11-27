"""Small HTTP client for the FastAPI prediction service."""

from __future__ import annotations

import os
from typing import Any

import httpx


def api_base_url() -> str:
    """Return the configured backend URL."""
    return os.getenv("SENTIMENTAI_API_URL", "http://127.0.0.1:8000").rstrip("/")


def get_json(path: str, timeout: float = 10.0) -> dict[str, Any]:
    """GET a JSON endpoint and raise a readable error for API failures."""
    try:
        response = httpx.get(f"{api_base_url()}{path}", timeout=timeout)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError as error:
        raise RuntimeError(
            "Could not reach the SentimentAI API. Start FastAPI and try again."
        ) from error


def post_json(
    path: str, payload: dict[str, Any], timeout: float = 30.0
) -> dict[str, Any]:
    """POST JSON to the API and translate server errors into user-facing messages."""
    try:
        response = httpx.post(f"{api_base_url()}{path}", json=payload, timeout=timeout)
        if response.is_error:
            try:
                detail = response.json().get("detail", "Request failed")
            except ValueError:
                detail = "Request failed"
            raise RuntimeError(f"API returned {response.status_code}: {detail}")
        return response.json()
    except httpx.HTTPError as error:
        raise RuntimeError(
            "Could not reach the SentimentAI API. Start FastAPI and try again."
        ) from error

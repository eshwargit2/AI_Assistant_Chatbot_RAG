"""Gemini API key configuration, fast local BGE embeddings, and cached LLM clients."""

import logging
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from fastapi import HTTPException
from langchain_core.embeddings import Embeddings
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)

from .local_embeddings import LOCAL_EMBEDDING_MODEL, LocalBGEEmbeddings

logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent


def _read_env() -> None:
    """Load backend/.env and project .env files."""
    load_dotenv(BACKEND_DIR / ".env", override=True)
    load_dotenv(PROJECT_ROOT / ".env", override=False)


_read_env()

EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "").strip() or "gemini-3.1-flash-lite"
MAX_OUTPUT_TOKENS = int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "1536") or "1536")


def _read_api_key() -> str:
    """Load .env files if needed and return the configured GOOGLE_API_KEY."""
    _read_env()
    return os.getenv("GOOGLE_API_KEY", "").strip()


def get_embedding_provider() -> str:
    """Return configured embedding provider mode: 'local' (default), 'auto', or 'gemini'."""
    _read_env()
    mode = os.getenv("EMBEDDING_PROVIDER", "local").strip().lower()
    if mode in {"auto", "local", "gemini"}:
        return mode
    return "local"


def is_api_key_configured() -> bool:
    """Return True when a non-placeholder GOOGLE_API_KEY is present."""
    api_key = _read_api_key()
    return bool(api_key) and api_key != "your_gemini_api_key_here"


def get_api_key() -> str:
    """Return the Gemini API key or raise 503 if not configured."""
    api_key = _read_api_key()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise HTTPException(
            status_code=503,
            detail="Gemini API key not found. Configure GOOGLE_API_KEY in backend/.env.",
        )
    return api_key


def is_quota_or_network_error(error: Exception) -> bool:
    """Return True when an embedding error indicates API quota exhaustion or connectivity block."""
    msg = str(error).lower()
    return any(
        marker in msg
        for marker in (
            "429",
            "resource_exhausted",
            "quota",
            "rate limit",
            "403",
            "forbidden",
            "timed out",
            "connection",
        )
    )


@lru_cache(maxsize=1)
def get_local_embeddings() -> LocalBGEEmbeddings:
    """Return a cached local BAAI/bge-small-en-v1.5 ONNX embedding model."""
    return LocalBGEEmbeddings()


@lru_cache(maxsize=2)
def _build_gemini_embeddings(api_key: str) -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=api_key,
    )


def get_embeddings() -> Embeddings:
    """Return configured embedding model (fast local BGE by default, or Gemini if selected)."""
    provider = get_embedding_provider()
    if provider == "local":
        return get_local_embeddings()
    if provider == "gemini":
        return _build_gemini_embeddings(get_api_key())
    if is_api_key_configured():
        return _build_gemini_embeddings(get_api_key())
    logger.info("GOOGLE_API_KEY not configured; defaulting embeddings to %s", LOCAL_EMBEDDING_MODEL)
    return get_local_embeddings()


@lru_cache(maxsize=4)
def _build_llm(api_key: str, max_tokens: int) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        google_api_key=api_key,
        temperature=0.0,
        max_output_tokens=max_tokens,
    )


def get_llm() -> ChatGoogleGenerativeAI:
    """Return a cached Gemini chat model for grounded answer generation."""
    return _build_llm(get_api_key(), MAX_OUTPUT_TOKENS)


def get_fast_llm() -> ChatGoogleGenerativeAI:
    """Return a cached low-token Gemini chat model for fast query rewriting."""
    return _build_llm(get_api_key(), 128)

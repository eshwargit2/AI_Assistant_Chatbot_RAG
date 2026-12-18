"""Gemini API key configuration and cached LLM/embedding client builders."""

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from fastapi import HTTPException
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent

EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "").strip() or "gemini-3.5-flash-lite"


def _read_api_key() -> str:
    """Load .env files if needed and return the configured GOOGLE_API_KEY."""
    load_dotenv(BACKEND_DIR / ".env", override=True)
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return os.getenv("GOOGLE_API_KEY", "").strip()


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


@lru_cache(maxsize=2)
def _build_embeddings(api_key: str) -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=api_key,
    )


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Return a cached Gemini embedding model for the active API key."""
    return _build_embeddings(get_api_key())


@lru_cache(maxsize=2)
def _build_llm(api_key: str) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        google_api_key=api_key,
        temperature=0.0,
    )


def get_llm() -> ChatGoogleGenerativeAI:
    """Return a cached Gemini chat model for the active API key."""
    return _build_llm(get_api_key())


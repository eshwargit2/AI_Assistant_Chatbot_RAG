"""Modular LLM package exposing Gemini clients, prompts, formatting, and generation."""

from .client import (
    CHAT_MODEL,
    EMBEDDING_MODEL,
    get_api_key,
    get_embeddings,
    get_llm,
    is_api_key_configured,
)
from .formatter import clean_answer, extract_response_text
from .prompts import ANSWER_PROMPT, CONTEXTUALIZE_PROMPT, format_chat_history
from .service import contextualize_question, generate_answer

__all__ = [
    "ANSWER_PROMPT",
    "CHAT_MODEL",
    "CONTEXTUALIZE_PROMPT",
    "EMBEDDING_MODEL",
    "clean_answer",
    "contextualize_question",
    "extract_response_text",
    "format_chat_history",
    "generate_answer",
    "get_api_key",
    "get_embeddings",
    "get_llm",
    "is_api_key_configured",
]


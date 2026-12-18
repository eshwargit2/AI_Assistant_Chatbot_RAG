"""High-level Gemini LLM operations for query contextualization and grounded Q&A."""

import logging
import time

from fastapi import HTTPException
from langchain_core.documents import Document

from .client import get_llm
from .formatter import clean_answer, extract_response_text
from .prompts import (
    ANSWER_PROMPT,
    CONTEXTUALIZE_PROMPT,
    FOLLOWUP_PATTERN,
    format_chat_history,
)

logger = logging.getLogger(__name__)


def _format_doc_header(document: Document) -> str:
    source = str(document.metadata.get("source") or "Document")
    raw_page = document.metadata.get("page")
    page_num = raw_page + 1 if isinstance(raw_page, int) else 1
    return f"[{source} | Page {page_num}]"


def _extract_tokens(response: object) -> dict[str, int]:
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        inp = int(usage.get("input_tokens") or 0)
        out = int(usage.get("output_tokens") or 0)
        tot = int(usage.get("total_tokens") or (inp + out))
        return {"input_tokens": inp, "output_tokens": out, "total_tokens": tot}
    return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


def contextualize_question(
    question: str,
    chat_history: list[dict[str, str]] | None = None,
) -> str:
    """Rewrite a follow-up question into a standalone search query when history applies."""
    history_text = format_chat_history(chat_history)
    if history_text == "None":
        return question

    words = question.split()
    if len(words) > 14 and not FOLLOWUP_PATTERN.search(question):
        return question

    t0 = time.perf_counter()
    try:
        response = (CONTEXTUALIZE_PROMPT | get_llm()).invoke(
            {"history": history_text, "question": question}
        )
        rewritten = clean_answer(extract_response_text(response.content))
        rewritten = " ".join(rewritten.splitlines()).strip()
        if rewritten and len(rewritten) <= 400:
            tokens = _extract_tokens(response)
            logger.info(
                "Contextualized query in %.1f ms (tokens=%s): %r -> %r",
                (time.perf_counter() - t0) * 1000.0,
                tokens["total_tokens"],
                question,
                rewritten,
            )
            return rewritten
    except Exception as exc:
        logger.warning("Query contextualization skipped due to error: %s", exc)
    return question


def generate_answer_with_metadata(
    question: str,
    documents: list[Document],
    chat_history: list[dict[str, str]] | None = None,
    calculations: str | None = None,
) -> tuple[str, dict[str, int]]:
    """Generate a grounded plain-text answer and return token usage metadata."""
    context = "\n\n---\n\n".join(
        f"{_format_doc_header(document)}\n{document.page_content}"
        for document in documents
    )
    history_text = format_chat_history(chat_history)
    calc_block = calculations or ""
    t0 = time.perf_counter()
    try:
        response = (ANSWER_PROMPT | get_llm()).invoke(
            {
                "context": context,
                "question": question,
                "history": history_text,
                "calculations": calc_block,
            }
        )
    except HTTPException:
        raise
    except Exception as error:
        logger.error("Gemini answer generation failed: %s", error)
        raise HTTPException(
            status_code=502,
            detail=f"Gemini answer generation failed: {error}",
        ) from error

    tokens = _extract_tokens(response)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logger.info(
        "Generated answer in %.1f ms (in=%d out=%d total=%d tokens)",
        elapsed_ms,
        tokens["input_tokens"],
        tokens["output_tokens"],
        tokens["total_tokens"],
    )
    return clean_answer(extract_response_text(response.content)), tokens


def generate_answer(
    question: str,
    documents: list[Document],
    chat_history: list[dict[str, str]] | None = None,
    calculations: str | None = None,
) -> str:
    """Generate a plain-text answer grounded in the retrieved PDF chunks."""
    answer, _ = generate_answer_with_metadata(
        question,
        documents,
        chat_history=chat_history,
        calculations=calculations,
    )
    return answer

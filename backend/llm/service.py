"""High-level Gemini LLM operations for query contextualization and grounded Q&A."""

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


def contextualize_question(
    question: str,
    chat_history: list[dict[str, str]] | None = None,
) -> str:
    """Rewrite a follow-up question into a standalone search query when history applies."""
    history_text = format_chat_history(chat_history)
    if history_text == "None":
        return question

    words = question.split()
    if len(words) > 12 and not FOLLOWUP_PATTERN.search(question):
        return question

    try:
        response = (CONTEXTUALIZE_PROMPT | get_llm()).invoke(
            {"history": history_text, "question": question}
        )
        rewritten = clean_answer(extract_response_text(response.content))
        rewritten = " ".join(rewritten.splitlines()).strip()
        if rewritten and len(rewritten) <= 400:
            return rewritten
    except Exception:
        pass
    return question


def generate_answer(
    question: str,
    documents: list[Document],
    chat_history: list[dict[str, str]] | None = None,
) -> str:
    """Generate a plain-text answer grounded in the retrieved PDF chunks."""
    context = "\n\n---\n\n".join(
        f"[{document.metadata.get('source', 'Document')} | Page {int(document.metadata.get('page', 0)) + 1}]\n{document.page_content}"
        for document in documents
    )
    history_text = format_chat_history(chat_history)
    try:
        response = (ANSWER_PROMPT | get_llm()).invoke(
            {"context": context, "question": question, "history": history_text}
        )
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail=f"Gemini answer generation failed: {error}",
        ) from error

    return clean_answer(extract_response_text(response.content))


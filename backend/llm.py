"""LLM, embedding model configuration, and answer formatting."""

import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from fastapi import HTTPException
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "").strip() or "gemini-3.5-flash-lite"

ANSWER_PROMPT = ChatPromptTemplate.from_template(
    """You are a highly accurate AI document analyst. Answer the user's question based strictly on the provided PDF context excerpts.

Follow these rules carefully:
1. Grounding: Use ONLY facts explicitly stated in the PDF Context below. Never invent, extrapolate, or rely on outside knowledge.
2. Accuracy & Detail: Read all excerpts carefully, including pipe-delimited table rows (|). Preserve exact numbers, dates, names, percentages, currencies, units, and technical terms verbatim as written in the context.
3. Synthesis & Multi-Part Questions: Combine relevant facts across excerpts or PDFs clearly. If a question has multiple parts and some are in the PDF while another is not, answer the supported parts accurately and explicitly state which specific part is not mentioned in the PDF.
4. Insufficient Evidence: If the provided context does not contain enough information to answer the question at all, respond ONLY with:
"I couldn't find this information in the PDF."
5. Citations: Reference the supporting page numbers naturally in parentheses, e.g., (Page 2) or (Document.pdf, Page 2) when multiple PDFs are provided. Only cite page numbers that appear in the excerpt headers.
6. Format: Return clean plain text only. Do not use Markdown symbols (**, __, `, #), bullet symbols (-, *, •), emoji, or JSON. Use plain numbered lines (1., 2.) or clear short paragraphs.

Recent Conversation History (for resolving follow-up references only; do NOT treat as PDF evidence):
{history}

PDF Context:
{context}

Question:
{question}
"""
)

CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_template(
    """Rewrite the follow-up question into a self-contained search query using the conversation history so a document search engine can find the right passages.
Rules:
- Resolve pronouns (it, they, that, this, those, he, she) and short references using the prior turns.
- Keep all specific terms, numbers, names, and constraints from the question.
- Do NOT answer the question. Return ONLY the rewritten standalone query as a single short line.

Conversation History:
{history}

Follow-up Question:
{question}
"""
)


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


def _is_emoji_or_format(character: str) -> bool:
    """Return True for format control chars or emoji pictographs, keeping °, ©, ®, ™."""
    if unicodedata.category(character) == "Cf":
        return True
    code = ord(character)
    return (
        0x1F300 <= code <= 0x1FAFF
        or 0x2600 <= code <= 0x27BF
        or 0x2300 <= code <= 0x23FF
        or 0xFE00 <= code <= 0xFE0F
    )


def clean_answer(answer: str) -> str:
    """Normalize LLM output into clean plain text."""
    answer = unicodedata.normalize("NFKC", answer)
    answer = re.sub(r"(?m)^[ \t]*#{1,6}[ \t]+", "", answer)
    answer = re.sub(r"(?m)^[ \t]*[-*+•][ \t]+", "", answer)
    answer = re.sub(r"(\*\*|__)(.*?)\1", r"\2", answer)
    answer = answer.replace("`", "").replace("~~", "")
    answer = "".join(
        character for character in answer if not _is_emoji_or_format(character)
    )
    answer = re.sub(r"[ \t]+\n", "\n", answer)
    answer = re.sub(r"\n{3,}", "\n\n", answer)
    return answer.strip()


def _extract_response_text(content: object) -> str:
    """Extract plain text from string or structured Gemini message content."""
    if isinstance(content, list):
        return "\n".join(
            item["text"]
            for item in content
            if isinstance(item, dict)
            and item.get("type") == "text"
            and isinstance(item.get("text"), str)
        )
    return str(content)


def format_chat_history(chat_history: list[dict[str, str]] | None) -> str:
    """Format recent non-empty conversation turns into a compact transcript."""
    if not chat_history:
        return "None"

    lines: list[str] = []
    for turn in chat_history[-6:]:
        role = str(turn.get("role", "")).strip().lower()
        content = str(turn.get("content", "")).strip()
        if role not in {"user", "assistant"} or not content:
            continue
        if len(content) > 500:
            content = content[:497].rstrip() + "..."
        label = "User" if role == "user" else "Assistant"
        lines.append(f"{label}: {content}")
    return "\n".join(lines) if lines else "None"


_FOLLOWUP_PATTERN = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those|he|she|his|her|"
    r"former|latter|same|above|previous|more|elaborate|explain further|"
    r"what about|how about|why did|how much was|and what)\b",
    re.IGNORECASE,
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
    if len(words) > 12 and not _FOLLOWUP_PATTERN.search(question):
        return question

    try:
        response = (CONTEXTUALIZE_PROMPT | get_llm()).invoke(
            {"history": history_text, "question": question}
        )
        rewritten = clean_answer(_extract_response_text(response.content))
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

    return clean_answer(_extract_response_text(response.content))

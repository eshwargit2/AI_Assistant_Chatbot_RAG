"""High-level Gemini LLM operations for query contextualization and grounded Q&A."""

import logging
import re
import time

from fastapi import HTTPException
from langchain_core.documents import Document

from .client import get_fast_llm, get_llm
from .formatter import clean_answer, extract_response_text
from .prompts import (
    ANSWER_PROMPT,
    CONTEXTUALIZE_PROMPT,
    FOLLOWUP_PATTERN,
    format_chat_history,
)

logger = logging.getLogger(__name__)

_LEADING_GREETING_RE = re.compile(
    r"^(?:hello|hi|hey|greetings|good\s+(?:morning|afternoon|evening))[!,.\s]+",
    re.IGNORECASE,
)
_ANSWER_PROJECT_ID_RE = re.compile(
    r"\b([A-Za-z]{1,8}[-_]\d{1,6}(?:[-_][A-Za-z0-9]{1,8})*)\b"
)
_NON_ID_PREFIXES = {
    "FY", "Q1", "Q2", "Q3", "Q4", "TLS", "AES", "SHA", "COVID", "ISO",
    "HTTP", "HTTPS", "UTF", "PAGE", "PART", "SEC", "FIG", "NO", "ID",
}
_UNAVAILABLE_PREFIX = "i'm sorry, but i couldn't find the requested information"

_FIRST_TURN_GREETING_RULE = (
    "This is the first message in this conversation. Start your answer with a brief, "
    "friendly 'Hello! ' before your response, unless the requested information is "
    "unavailable (in which case respond ONLY with the exact unavailable fallback message)."
)
_FOLLOWUP_GREETING_RULE = (
    "This is a follow-up message in an ongoing conversation. Do NOT include any greeting "
    "(such as 'Hello', 'Hi', 'Hey', or 'Good morning')—answer the question directly."
)


def _enforce_greeting_rule(answer: str, is_first_turn: bool) -> str:
    """Ensure a greeting appears only on the first turn of a conversation."""
    clean = answer.strip()
    if not clean:
        return clean

    # Strip any accidental greeting in front of the unavailable fallback message.
    stripped_unavailable = _LEADING_GREETING_RE.sub("", clean).lstrip()
    if stripped_unavailable.lower().startswith(_UNAVAILABLE_PREFIX):
        return stripped_unavailable

    if is_first_turn:
        if not _LEADING_GREETING_RE.match(clean):
            return f"Hello! {clean}"
        return clean

    if stripped_unavailable:
        return stripped_unavailable[0].upper() + stripped_unavailable[1:]
    return clean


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
        response = (CONTEXTUALIZE_PROMPT | get_fast_llm()).invoke(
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


def _verify_requested_project_ids(
    answer: str,
    requested_project_ids: list[str] | None,
) -> str:
    """Verify any project IDs mentioned in the answer match requested_project_ids."""
    if not requested_project_ids:
        return answer
    allowed = {pid.upper() for pid in requested_project_ids}
    found_in_answer = {
        m.group(1).upper()
        for m in _ANSWER_PROJECT_ID_RE.finditer(answer)
        if re.split(r"[-_0-9]", m.group(1).upper(), maxsplit=1)[0] not in _NON_ID_PREFIXES
    }
    unexpected = found_in_answer - allowed
    if not unexpected:
        return answer

    logger.warning(
        "Filtered unexpected non-requested project IDs %s from answer (requested=%s)",
        sorted(unexpected),
        sorted(allowed),
    )
    kept_lines: list[str] = []
    for line in answer.splitlines():
        line_ids = {
            m.group(1).upper()
            for m in _ANSWER_PROJECT_ID_RE.finditer(line)
            if re.split(r"[-_0-9]", m.group(1).upper(), maxsplit=1)[0] not in _NON_ID_PREFIXES
        }
        if line_ids & unexpected:
            continue
        kept_lines.append(line)
    filtered = "\n".join(kept_lines).strip()
    if filtered:
        return filtered
    return (
        f"I'm sorry, the requested project record(s) ({', '.join(requested_project_ids)}) "
        "could not be verified in the uploaded document."
    )


def generate_answer_with_metadata(
    question: str,
    documents: list[Document],
    chat_history: list[dict[str, str]] | None = None,
    calculations: str | None = None,
    project_constraints: str | None = None,
    requested_project_ids: list[str] | None = None,
) -> tuple[str, dict[str, int]]:
    """Generate a grounded plain-text answer and return token usage metadata."""
    context = "\n\n---\n\n".join(
        f"{_format_doc_header(document)}\n{document.page_content}"
        for document in documents
    )
    history_text = format_chat_history(chat_history)
    is_first_turn = history_text == "None"
    greeting_rule = _FIRST_TURN_GREETING_RULE if is_first_turn else _FOLLOWUP_GREETING_RULE
    calc_block = calculations or ""
    proj_block = project_constraints or ""
    t0 = time.perf_counter()
    try:
        response = (ANSWER_PROMPT | get_llm()).invoke(
            {
                "context": context,
                "question": question,
                "history": history_text,
                "calculations": calc_block,
                "project_constraints": proj_block,
                "greeting_rule": greeting_rule,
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
    cleaned = clean_answer(extract_response_text(response.content))
    verified = _verify_requested_project_ids(cleaned, requested_project_ids)
    return _enforce_greeting_rule(verified, is_first_turn), tokens


def generate_answer(
    question: str,
    documents: list[Document],
    chat_history: list[dict[str, str]] | None = None,
    calculations: str | None = None,
    project_constraints: str | None = None,
    requested_project_ids: list[str] | None = None,
) -> str:
    """Generate a plain-text answer grounded in the retrieved PDF chunks."""
    answer, _ = generate_answer_with_metadata(
        question,
        documents,
        chat_history=chat_history,
        calculations=calculations,
        project_constraints=project_constraints,
        requested_project_ids=requested_project_ids,
    )
    return answer

"""Prompt templates and conversation history formatting for Gemini calls."""

import re

from langchain_core.prompts import ChatPromptTemplate

ANSWER_PROMPT = ChatPromptTemplate.from_template(
    """You are a highly accurate AI document analyst. Answer the user's question directly and strictly from the provided PDF Context excerpts.

Follow these rules carefully:
1. Grounding: Use ONLY facts explicitly stated in the PDF Context below. Never invent, extrapolate, or rely on outside knowledge.
2. Relevance & Focus: Answer ONLY what the user asked, concisely and directly. Exclude unrelated facts or background details from other excerpts.
3. Accuracy & Detail: Read all excerpts carefully, including pipe-delimited table rows (|). Preserve exact numbers, dates, names, percentages, currencies, units, and technical terms verbatim as written in the context. If Verified Calculations are provided below, verify numerical totals, differences, or percentages against them.
4. Synthesis & Multi-Part Questions: Combine relevant facts across excerpts or PDFs clearly. If a question has multiple parts and some are in the PDF while another is not, answer the supported parts accurately and explicitly state which specific part is not mentioned in the PDF.
5. Insufficient Evidence: If the provided context does not contain enough information to answer the question at all, respond ONLY with:
"I couldn't find this information in the PDF."
6. Precision Citations: Reference the exact supporting page number(s) naturally in parentheses, e.g., (Page 2) or (Document.pdf, Page 2) when multiple PDFs are provided.
   - Cite ONLY pages from the excerpt headers whose text directly supports that claim.
   - When the exact same fact appears in both a primary detailed section page and a later summary/recap page, cite ONLY the primary detailed section page unless the summary page adds unique details.
7. Format: Return clean plain text only. Do not use Markdown symbols (**, __, `, #), bullet symbols (-, *, •), emoji, or JSON. Use plain numbered lines (1., 2.) or clear short paragraphs.

Recent Conversation History (for resolving follow-up references only; do NOT treat as PDF evidence):
{history}

{calculations}PDF Context:
{context}

Question:
{question}
"""
)

CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_template(
    """Rewrite the follow-up question into a focused, self-contained search query using the conversation history so a document search engine can find the exact passages.
Rules:
- Resolve pronouns (it, they, that, this, those, he, she) and implicit subjects using the prior turns.
- Keep all specific terms, numbers, names, and constraints from the follow-up question.
- Keep the query concise and targeted to the exact topic asked; do not broaden it into a general summary.
- Do NOT answer the question. Return ONLY the rewritten standalone query as a single short line.

Conversation History:
{history}

Follow-up Question:
{question}
"""
)

FOLLOWUP_PATTERN = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those|he|she|his|her|"
    r"former|latter|same|above|previous|earlier|mentioned|second|first|"
    r"more|elaborate|explain further|what about|how about|why did|how much|"
    r"and what|compare those|that section|that document)\b",
    re.IGNORECASE,
)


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

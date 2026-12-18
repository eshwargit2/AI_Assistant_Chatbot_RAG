"""Plain-text response extraction and formatting utilities for LLM output."""

import re
import unicodedata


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


def extract_response_text(content: object) -> str:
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


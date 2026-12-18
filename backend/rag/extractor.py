"""PDF text extraction, table preservation, edge cleanup, and thumbnail rendering."""

import base64
import re
from collections import Counter

import pymupdf
from fastapi import HTTPException
from langchain_core.documents import Document

_LIST_START_RE = re.compile(r"^(?:[-*+•]|\d+[.)]|[a-zA-Z][.)])\s+")


def _format_table_rows(rows: list[list[str | None]]) -> str:
    """Convert extracted PDF table cells into pipe-delimited rows."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cells = [re.sub(r"\s+", " ", str(cell or "")).strip() for cell in row]
        if any(cells):
            cleaned_rows.append(cells)

    if len(cleaned_rows) < 2:
        return ""

    non_empty_cols = [
        col_idx
        for col_idx in range(max(len(r) for r in cleaned_rows))
        if any(col_idx < len(r) and r[col_idx] for r in cleaned_rows)
    ]
    if len(non_empty_cols) < 2:
        return ""

    lines = [
        " | ".join(r[c] if c < len(r) else "" for c in non_empty_cols).strip(" |")
        for r in cleaned_rows
    ]
    return "\n".join(line for line in lines if line)


def _bbox_overlap_ratio(
    block_bbox: tuple[float, float, float, float],
    table_bbox: tuple[float, float, float, float],
) -> float:
    """Return fraction of block area covered by table_bbox."""
    bx0, by0, bx1, by1 = block_bbox
    tx0, ty0, tx1, ty1 = table_bbox
    block_area = max(1.0, (bx1 - bx0) * (by1 - by0))
    ix0 = max(bx0, tx0)
    iy0 = max(by0, ty0)
    ix1 = min(bx1, tx1)
    iy1 = min(by1, ty1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return ((ix1 - ix0) * (iy1 - iy0)) / block_area


def _reflow_paragraph_lines(text: str) -> str:
    """Clean hyphenation and join mid-sentence PDF line wraps while keeping headings/lists/tables."""
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)

    lines = [line.strip() for line in text.splitlines()]
    merged: list[str] = []
    for line in lines:
        if not line:
            if merged and merged[-1] != "":
                merged.append("")
            continue

        if not merged or merged[-1] == "":
            merged.append(line)
            continue

        prev = merged[-1]
        is_table = "|" in prev or "|" in line
        is_list = bool(_LIST_START_RE.match(line))
        ends_sentence = prev[-1] in ".!?:;|"
        mid_sentence_wrap = (
            len(prev) >= 45
            or prev[-1] in ",-(/"
            or line[0].islower()
        )

        if not is_table and not is_list and not ends_sentence and mid_sentence_wrap:
            merged[-1] = f"{prev} {line}"
        else:
            merged.append(line)

    result = "\n".join(merged)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def _clean_page_text(text: str) -> str:
    """Fix line-wrap hyphenation, broken prose wraps, and excessive whitespace."""
    return _reflow_paragraph_lines(text)


def _extract_page_text(page: pymupdf.Page) -> str:
    """Extract page text in reading order while preserving structured tables."""
    tables_info: list[tuple[tuple[float, float, float, float], str]] = []
    try:
        table_finder = page.find_tables()
        for table in getattr(table_finder, "tables", []):
            if table.row_count >= 2 and table.col_count >= 2:
                formatted = _format_table_rows(table.extract())
                if formatted:
                    tables_info.append((tuple(table.bbox), formatted))
    except Exception:
        tables_info = []

    if not tables_info:
        return _clean_page_text(page.get_text("text"))

    try:
        blocks = [
            b for b in page.get_text("blocks")
            if len(b) >= 7 and b[6] == 0 and str(b[4]).strip()
        ]
    except Exception:
        return _clean_page_text(page.get_text("text"))

    emitted_tables: set[int] = set()
    segments: list[str] = []
    for block in blocks:
        bbox = (float(block[0]), float(block[1]), float(block[2]), float(block[3]))
        matched_table_idx = None
        for idx, (table_bbox, _) in enumerate(tables_info):
            if _bbox_overlap_ratio(bbox, table_bbox) >= 0.45:
                matched_table_idx = idx
                break

        if matched_table_idx is not None:
            if matched_table_idx not in emitted_tables:
                emitted_tables.add(matched_table_idx)
                segments.append(tables_info[matched_table_idx][1])
        else:
            cleaned_block = _clean_page_text(str(block[4]))
            if cleaned_block:
                segments.append(cleaned_block)

    for idx, (_, formatted) in enumerate(tables_info):
        if idx not in emitted_tables:
            segments.append(formatted)

    return "\n\n".join(segments).strip()


def _strip_repeated_edge_lines(pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Remove identical boilerplate header/footer lines repeated across most pages."""
    if len(pages) < 3:
        return pages

    top_counts: Counter[str] = Counter()
    bottom_counts: Counter[str] = Counter()
    split_pages: list[tuple[int, list[str]]] = []

    for page_num, text in pages:
        lines = [ln for ln in text.splitlines() if ln.strip()]
        split_pages.append((page_num, lines))
        if lines:
            if len(lines[0]) <= 100:
                top_counts[lines[0].strip()] += 1
            if len(lines) > 1 and len(lines[-1]) <= 100:
                bottom_counts[lines[-1].strip()] += 1

    threshold = max(3, (len(pages) // 2) + 1)
    repeated_tops = {ln for ln, count in top_counts.items() if count >= threshold}
    repeated_bottoms = {ln for ln, count in bottom_counts.items() if count >= threshold}

    if not repeated_tops and not repeated_bottoms:
        return pages

    cleaned_pages: list[tuple[int, str]] = []
    for page_num, lines in split_pages:
        if lines and lines[0].strip() in repeated_tops:
            lines = lines[1:]
        if lines and lines[-1].strip() in repeated_bottoms:
            lines = lines[:-1]
        joined = "\n".join(lines).strip()
        if joined:
            cleaned_pages.append((page_num, joined))
    return cleaned_pages


def load_pdf(pdf_bytes: bytes, filename: str) -> tuple[list[Document], str | None]:
    """Extract sorted, table-aware cleaned text from each page and render a page-1 thumbnail."""
    try:
        pdf_document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError, ValueError) as error:
        raise HTTPException(
            status_code=422, detail="The uploaded file is not a readable PDF."
        ) from error

    extracted_pages: list[tuple[int, str]] = []
    thumbnail: str | None = None
    try:
        if len(pdf_document) > 0:
            first_page = pdf_document[0]
            scale = min(0.75, 360.0 / max(1.0, first_page.rect.width))
            pix = first_page.get_pixmap(
                matrix=pymupdf.Matrix(scale, scale),
                alpha=False,
            )
            encoded = base64.b64encode(pix.tobytes("jpeg")).decode("ascii")
            thumbnail = f"data:image/jpeg;base64,{encoded}"

        for page_number, page in enumerate(pdf_document):
            cleaned = _extract_page_text(page)
            if cleaned:
                extracted_pages.append((page_number, cleaned))
    finally:
        pdf_document.close()

    extracted_pages = _strip_repeated_edge_lines(extracted_pages)
    documents = [
        Document(
            page_content=text,
            metadata={"page": page_number, "source": filename},
        )
        for page_number, text in extracted_pages
    ]
    return documents, thumbnail


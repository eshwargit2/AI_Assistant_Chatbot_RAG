"""PDF extraction, chunking, hybrid retrieval, and LangGraph RAG pipeline."""

import base64
import math
import re
import uuid
from collections import Counter
from dataclasses import dataclass, field
from typing import Literal, TypedDict

import pymupdf
from fastapi import HTTPException
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph

try:
    from backend.llm import contextualize_question, generate_answer, get_embeddings
except ImportError:
    from llm import contextualize_question, generate_answer, get_embeddings

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 220
MAX_CONTEXT_CHUNKS = 10
MAX_SUMMARY_CHUNKS = 12
MAX_CONTEXT_CHARS = 14000
NO_ANSWER_TEXT = "I couldn't find this information in the PDF."

STOPWORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "been", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "how",
    "i", "in", "is", "it", "its", "me", "my", "of", "on", "or", "please",
    "should", "tell", "that", "the", "their", "them", "there", "these", "they",
    "this", "those", "to", "was", "were", "what", "when", "where", "which",
    "who", "why", "will", "with", "would", "you", "your",
}

SUMMARY_KEYWORDS = {
    "summarize", "summary", "overview", "key points", "main points",
    "highlights", "takeaways", "compare", "comparison", "outline",
    "key findings", "main findings", "table of contents", "all topics",
    "all sections",
}

SUMMARY_PATTERNS = (
    re.compile(r"\bwhat\s+is\s+(?:this|the)\s+(?:pdf|document|file|paper|report)\s+about\b", re.IGNORECASE),
    re.compile(r"\bexplain\s+(?:this|the)\s+(?:pdf|document|file|paper|report|everything)\b", re.IGNORECASE),
    re.compile(r"\blist\s+(?:all|the)\s+(?:key|main)?\s*(?:points|topics|sections|features|findings|requirements|items)\b", re.IGNORECASE),
    re.compile(r"\b(?:main|core|overall)\s+(?:idea|theme|topic|purpose|conclusions?)\b", re.IGNORECASE),
)

_LIST_START_RE = re.compile(r"^(?:[-*+•]|\d+[.)]|[a-zA-Z][.)])\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*")
_PAGE_MENTION_RE = re.compile(
    r"\b(?:pages?|pp?\.?)\s*(\d+(?:\s*(?:,|and|&|-|to)\s*\d+)*)",
    re.IGNORECASE,
)


@dataclass
class PDFSession:
    """Holds an indexed PDF vector store, raw chunks, and metadata."""

    vector_db: Chroma
    pdf_name: str
    page_count: int
    chunk_count: int
    chunks: list[Document] = field(default_factory=list)
    is_cosine: bool = False


class RagState(TypedDict, total=False):
    """Shared state passed through the LangGraph RAG workflow."""

    session_ids: list[uuid.UUID]
    question: str
    search_query: str
    chat_history: list[dict[str, str]]
    documents: list[Document]
    primary_documents: list[Document]
    fallback_filename: str
    answer: str
    sources: list[int]
    source_citations: list[dict[str, object]]


pdf_sessions: dict[uuid.UUID, PDFSession] = {}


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


def split_documents(documents: list[Document]) -> list[Document]:
    """Split extracted PDF pages into sentence-aware overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", ". ", "? ", "! ", "; ", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx
    return chunks


def index_pdf(
    session_id: uuid.UUID,
    pdf_bytes: bytes,
    filename: str,
) -> dict[str, object]:
    """Extract, chunk, embed, and store a PDF under the given session ID."""
    documents, thumbnail = load_pdf(pdf_bytes, filename)
    if not documents:
        raise HTTPException(
            status_code=422,
            detail="No readable text found. This PDF may contain scanned images.",
        )

    chunks = split_documents(documents)
    try:
        vector_db = Chroma.from_documents(
            documents=chunks,
            embedding=get_embeddings(),
            collection_name=f"document_{uuid.uuid4().hex}",
            collection_metadata={"hnsw:space": "cosine"},
        )
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail=f"PDF embedding failed: {error}",
        ) from error

    pdf_sessions[session_id] = PDFSession(
        vector_db=vector_db,
        pdf_name=filename,
        page_count=len(documents),
        chunk_count=len(chunks),
        chunks=chunks,
        is_cosine=True,
    )
    return {
        "filename": filename,
        "pages": len(documents),
        "chunks": len(chunks),
        "thumbnail": thumbnail,
    }


def has_pdf_session(session_id: uuid.UUID) -> bool:
    """Return True when an indexed vector session is active in memory."""
    return session_id in pdf_sessions


def delete_pdf_session(session_id: uuid.UUID) -> bool:
    """Remove an indexed PDF session if present."""
    return pdf_sessions.pop(session_id, None) is not None


def _normalize_stem(token: str) -> str:
    """Apply lightweight English suffix normalization for lexical recall."""
    if len(token) >= 5 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) >= 6 and token.endswith("ing"):
        return token[:-3]
    if len(token) >= 5 and token.endswith("ed"):
        return token[:-2]
    if len(token) >= 4 and token.endswith("es") and not token.endswith(("ss", "us")):
        return token[:-2]
    if len(token) >= 4 and token.endswith("s") and not token.endswith(("ss", "us")):
        return token[:-1]
    return token


def _tokenize(text: str, include_stems: bool = True) -> list[str]:
    """Extract normalized alphanumeric tokens and compound sub-tokens."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if raw in STOPWORDS:
            continue
        is_numeric = any(ch.isdigit() for ch in raw)
        if len(raw) > 1 or is_numeric:
            tokens.append(raw)
            if include_stems and not is_numeric:
                stem = _normalize_stem(raw)
                if stem != raw and len(stem) > 1:
                    tokens.append(stem)

        parts = re.split(r"[._/-]+", raw)
        if len(parts) > 1:
            for part in parts:
                if part and part not in STOPWORDS and (len(part) > 1 or any(c.isdigit() for c in part)):
                    tokens.append(part)
    return tokens


def _extract_query_terms(question: str) -> list[str]:
    """Return deduplicated non-stopword query terms preserving order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in _TOKEN_RE.findall(question.lower()):
        if raw in STOPWORDS:
            continue
        if len(raw) > 1 or any(ch.isdigit() for ch in raw):
            if raw not in seen:
                seen.add(raw)
                ordered.append(raw)
    return ordered


def _is_broad_summary_query(question: str) -> bool:
    q_lower = question.lower()
    if any(keyword in q_lower for keyword in SUMMARY_KEYWORDS):
        return True
    return any(pattern.search(q_lower) for pattern in SUMMARY_PATTERNS)


def _doc_key(doc: Document, fallback_source: str = "") -> tuple[str, int, str]:
    source = str(doc.metadata.get("source") or fallback_source)
    page = int(doc.metadata.get("page", 0))
    return (source, page, doc.page_content[:160])


def _exact_match_bonus(
    doc: Document,
    exact_terms: list[str],
    is_multi_session: bool,
    raw_query: str,
) -> float:
    """Reward exact numeric/identifier matches, query bigrams, and explicit filename mentions."""
    if not exact_terms:
        return 0.0

    text_lower = doc.page_content.lower()
    word_set = set(_TOKEN_RE.findall(text_lower))

    bonus = 0.0
    numeric_terms = [t for t in exact_terms if any(ch.isdigit() for ch in t)]
    if numeric_terms:
        num_hits = sum(1 for t in numeric_terms if t in word_set or t in text_lower)
        bonus += 0.25 * (num_hits / len(numeric_terms))

    if len(exact_terms) >= 2:
        bigram_hits = 0
        total_bigrams = len(exact_terms) - 1
        for i in range(total_bigrams):
            bigram = f"{exact_terms[i]} {exact_terms[i + 1]}"
            if bigram in text_lower:
                bigram_hits += 1
        if bigram_hits:
            bonus += 0.20 * (bigram_hits / total_bigrams)

    if len(raw_query) > 6 and raw_query.lower() in text_lower:
        bonus += 0.20

    if is_multi_session:
        source_lower = str(doc.metadata.get("source", "")).lower()
        source_tokens = set(re.findall(r"[a-z0-9]+", source_lower)) - {"pdf"}
        if source_tokens and any(t in source_tokens for t in exact_terms if len(t) >= 3):
            bonus += 0.15

    return bonus


def _compute_bm25_scores(
    all_chunks: list[Document],
    query_tokens: list[str],
) -> dict[tuple[str, int, str], float]:
    """Compute BM25 relevance scores across all active chunks."""
    if not all_chunks or not query_tokens:
        return {}

    unique_q = list(dict.fromkeys(query_tokens))
    doc_tokens_list: list[list[str]] = []
    doc_freqs: Counter[str] = Counter()

    for chunk in all_chunks:
        toks = _tokenize(chunk.page_content, include_stems=True)
        doc_tokens_list.append(toks)
        for tok in set(toks):
            if tok in unique_q:
                doc_freqs[tok] += 1

    num_docs = len(all_chunks)
    avg_dl = sum(len(t) for t in doc_tokens_list) / max(1, num_docs)
    k1 = 1.5
    b = 0.75

    scores: dict[tuple[str, int, str], float] = {}
    for chunk, toks in zip(all_chunks, doc_tokens_list):
        if not toks:
            continue
        tf_counts = Counter(toks)
        dl = len(toks)
        score = 0.0
        for q_tok in unique_q:
            tf = tf_counts.get(q_tok, 0)
            if tf == 0:
                continue
            df = doc_freqs.get(q_tok, 0)
            idf = math.log(((num_docs - df + 0.5) / (df + 0.5)) + 1.0)
            denom = tf + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
            score += idf * ((tf * (k1 + 1.0)) / denom)
        if score > 0.0:
            scores[_doc_key(chunk)] = score
    return scores


def _fetch_session_candidates(
    session: PDFSession,
    question: str,
    fetch_k: int,
) -> list[tuple[Document, float]]:
    """Fetch semantic candidates from Chroma, falling back to basic retriever if mocked."""
    limit = min(fetch_k, max(1, session.chunk_count))
    search_fn = getattr(session.vector_db, "similarity_search_with_score", None)
    if callable(search_fn):
        raw_results = search_fn(question, k=limit)
        if (
            isinstance(raw_results, list)
            and raw_results
            and isinstance(raw_results[0], tuple)
            and len(raw_results[0]) == 2
        ):
            scored: list[tuple[Document, float]] = []
            for doc, distance in raw_results:
                dist = max(0.0, float(distance))
                if session.is_cosine:
                    semantic = max(0.0, 1.0 - dist)
                else:
                    semantic = 1.0 / (1.0 + dist)
                scored.append((doc, semantic))
            return scored

    docs = session.vector_db.as_retriever(
        search_kwargs={"k": limit}
    ).invoke(question)
    return [
        (doc, max(0.1, 1.0 - (idx * 0.05)))
        for idx, doc in enumerate(docs)
    ]


def _expand_with_neighbors(
    primary_docs: list[Document],
    sessions: list[PDFSession],
    max_chunks: int,
) -> list[Document]:
    """Expand top hits with adjacent chunks from the same PDF within budget."""
    chunk_lookup: dict[tuple[str, int], Document] = {}
    for session in sessions:
        for chunk in session.chunks:
            idx = chunk.metadata.get("chunk_index")
            if isinstance(idx, int):
                src = str(chunk.metadata.get("source") or session.pdf_name)
                chunk_lookup[(src, idx)] = chunk

    selected: list[Document] = []
    seen_keys: set[tuple[str, int, str]] = set()
    total_chars = 0

    def try_add(doc: Document) -> bool:
        nonlocal total_chars
        key = _doc_key(doc)
        if key in seen_keys:
            return False
        if len(selected) >= max_chunks:
            return False
        doc_len = len(doc.page_content)
        if selected and (total_chars + doc_len) > MAX_CONTEXT_CHARS:
            return False
        seen_keys.add(key)
        selected.append(doc)
        total_chars += doc_len
        return True

    for doc in primary_docs:
        try_add(doc)

    expand_count = 4 if len(sessions) == 1 else 3
    for doc in primary_docs[:expand_count]:
        idx = doc.metadata.get("chunk_index")
        src = str(doc.metadata.get("source") or "")
        if not isinstance(idx, int):
            continue
        for neighbor_idx in (idx - 1, idx + 1):
            neighbor = chunk_lookup.get((src, neighbor_idx))
            if neighbor is not None:
                try_add(neighbor)

    return selected


def retrieve_relevant_documents(
    session_ids: list[uuid.UUID],
    question: str,
    search_query: str | None = None,
) -> tuple[list[Document], list[Document], list[PDFSession]]:
    """Retrieve, fuse (vector + BM25 RRF), and neighbor-expand chunks."""
    sessions = [
        pdf_sessions[sid] for sid in session_ids if sid in pdf_sessions
    ]
    if not sessions:
        raise HTTPException(
            status_code=409,
            detail="Upload and process a PDF before asking a question.",
        )

    effective_query = (search_query or question).strip() or question
    exact_terms = _extract_query_terms(
        f"{question} {effective_query}" if effective_query != question else question
    )
    query_tokens = _tokenize(
        f"{question} {effective_query}" if effective_query != question else question,
        include_stems=True,
    )
    is_summary = _is_broad_summary_query(question) or _is_broad_summary_query(effective_query)
    is_multi_session = len(sessions) > 1
    fetch_k = 15 if not is_multi_session else 10

    all_chunks: list[Document] = [
        chunk for session in sessions for chunk in session.chunks
    ]
    bm25_scores = _compute_bm25_scores(all_chunks, query_tokens)
    max_bm25 = max(bm25_scores.values(), default=0.0)

    bm25_ranked_keys = sorted(
        bm25_scores.keys(), key=lambda k: bm25_scores[k], reverse=True
    )
    bm25_rank_map = {key: idx + 1 for idx, key in enumerate(bm25_ranked_keys)}

    candidates: dict[tuple[str, int, str], dict[str, object]] = {}

    def register_doc(doc: Document, fallback_source: str) -> dict[str, object]:
        key = _doc_key(doc, fallback_source)
        entry = candidates.get(key)
        if entry is None:
            entry = {
                "doc": doc,
                "sem_score": 0.0,
                "vec_rank": None,
            }
            candidates[key] = entry
        return entry

    for session in sessions:
        sem_hits = _fetch_session_candidates(session, effective_query, fetch_k)
        for rank_idx, (doc, sem_score) in enumerate(sem_hits, start=1):
            entry = register_doc(doc, session.pdf_name)
            if sem_score > float(entry["sem_score"]):
                entry["sem_score"] = sem_score
            existing_rank = entry["vec_rank"]
            if existing_rank is None or rank_idx < int(existing_rank):
                entry["vec_rank"] = rank_idx

        if effective_query != question:
            orig_hits = _fetch_session_candidates(session, question, max(5, fetch_k // 2))
            for rank_idx, (doc, sem_score) in enumerate(orig_hits, start=1):
                entry = register_doc(doc, session.pdf_name)
                if sem_score > float(entry["sem_score"]):
                    entry["sem_score"] = sem_score
                existing_rank = entry["vec_rank"]
                if existing_rank is None or rank_idx < int(existing_rank):
                    entry["vec_rank"] = rank_idx

    chunk_by_key = {_doc_key(c): c for c in all_chunks}
    for key in bm25_ranked_keys[:15]:
        chunk = chunk_by_key.get(key)
        if chunk is not None:
            register_doc(chunk, str(chunk.metadata.get("source", "")))

    scored_candidates: list[tuple[Document, float]] = []
    for key, entry in candidates.items():
        doc = entry["doc"]
        assert isinstance(doc, Document)
        sem_score = float(entry["sem_score"])
        vec_rank = entry["vec_rank"]
        bm25_raw = bm25_scores.get(key, 0.0)
        norm_bm25 = (bm25_raw / max_bm25) if max_bm25 > 0.0 else 0.0
        bm25_rank = bm25_rank_map.get(key)

        rrf = 0.0
        if isinstance(vec_rank, int):
            rrf += 1.0 / (60.0 + vec_rank)
        if isinstance(bm25_rank, int):
            rrf += 1.0 / (60.0 + bm25_rank)

        bonus = _exact_match_bonus(doc, exact_terms, is_multi_session, question)
        combined = (rrf * 30.0) + (0.65 * sem_score) + (0.45 * norm_bm25) + bonus
        scored_candidates.append((doc, combined))

    summary_samples: list[Document] = []
    if is_summary:
        for session in sessions:
            if not session.chunks:
                continue
            total = len(session.chunks)
            sample_indices = sorted({
                0,
                total // 4,
                total // 2,
                (3 * total) // 4,
                total - 1,
            })
            for idx in sample_indices:
                summary_samples.append(session.chunks[idx])

    scored_candidates.sort(key=lambda item: item[1], reverse=True)

    primary_limit = 8 if is_summary else 6
    primary_docs = [doc for doc, _ in scored_candidates[:primary_limit]]

    max_chunks = MAX_SUMMARY_CHUNKS if is_summary else MAX_CONTEXT_CHUNKS
    if is_summary:
        selected_docs: list[Document] = []
        seen_keys: set[tuple[str, int, str]] = set()
        total_chars = 0
        for doc in summary_samples + primary_docs:
            key = _doc_key(doc)
            if key in seen_keys or len(selected_docs) >= max_chunks:
                continue
            if selected_docs and (total_chars + len(doc.page_content)) > MAX_CONTEXT_CHARS:
                continue
            seen_keys.add(key)
            selected_docs.append(doc)
            total_chars += len(doc.page_content)
    else:
        selected_docs = _expand_with_neighbors(primary_docs, sessions, max_chunks)

    def _doc_sort_key(d: Document) -> tuple[str, int, int]:
        return (
            str(d.metadata.get("source", "")),
            int(d.metadata.get("page", 0)),
            int(d.metadata.get("chunk_index", 0)),
        )

    primary_docs.sort(key=_doc_sort_key)
    selected_docs.sort(key=_doc_sort_key)
    return selected_docs, primary_docs, sessions


def build_citations(
    documents: list[Document],
    fallback_filename: str,
) -> tuple[list[int], list[dict[str, object]]]:
    """Collect sorted page numbers and per-file page citations."""
    sources = sorted(
        {
            document.metadata["page"] + 1
            for document in documents
            if isinstance(document.metadata.get("page"), int)
        }
    )

    pages_by_file: dict[str, set[int]] = {}
    for document in documents:
        src_name = str(document.metadata.get("source") or fallback_filename)
        page_idx = document.metadata.get("page")
        if isinstance(page_idx, int):
            pages_by_file.setdefault(src_name, set()).add(page_idx + 1)

    source_citations = [
        {"filename": name, "pages": sorted(pages)}
        for name, pages in pages_by_file.items()
    ]
    return sources, source_citations


def _extract_cited_pages(answer: str) -> set[int]:
    """Extract 1-based page numbers explicitly referenced in the generated answer."""
    cited: set[int] = set()
    for match in _PAGE_MENTION_RE.finditer(answer):
        nums = [int(n) for n in re.findall(r"\d+", match.group(1))]
        if "-" in match.group(1) or "to" in match.group(1).lower():
            if len(nums) == 2 and 1 <= nums[0] <= nums[1] and (nums[1] - nums[0]) <= 20:
                cited.update(range(nums[0], nums[1] + 1))
                continue
        cited.update(n for n in nums if n >= 1)
    return cited


def retrieve_node(state: RagState) -> RagState:
    """LangGraph node: contextualize follow-ups, retrieve chunks, and build initial citations."""
    question = state["question"]
    chat_history = state.get("chat_history")
    search_query = (
        contextualize_question(question, chat_history)
        if chat_history
        else question
    )
    documents, primary_documents, sessions = retrieve_relevant_documents(
        state["session_ids"], question, search_query=search_query
    )
    fallback_filename = (
        str(documents[0].metadata.get("source") or sessions[0].pdf_name)
        if documents
        else sessions[0].pdf_name
    )
    sources, source_citations = build_citations(
        primary_documents or documents, fallback_filename
    )
    return {
        "search_query": search_query,
        "documents": documents,
        "primary_documents": primary_documents,
        "fallback_filename": fallback_filename,
        "sources": sources,
        "source_citations": source_citations,
    }


def route_after_retrieval(
    state: RagState,
) -> Literal["generate", "fallback"]:
    """Route to answer generation when chunks exist, otherwise fallback."""
    if state.get("documents"):
        return "generate"
    return "fallback"


def generate_node(state: RagState) -> RagState:
    """LangGraph node: generate a grounded answer and refine verified citations."""
    documents = state["documents"]
    answer = generate_answer(
        state["question"],
        documents,
        chat_history=state.get("chat_history"),
    )

    if answer.strip() == NO_ANSWER_TEXT:
        return {"answer": answer, "sources": [], "source_citations": []}

    cited_pages = _extract_cited_pages(answer)
    if cited_pages:
        distinct_sources = {
            str(doc.metadata.get("source") or "")
            for doc in documents
            if doc.metadata.get("source")
        }
        answer_lower = answer.lower()
        mentioned_sources = {
            src
            for src in distinct_sources
            if src.lower() in answer_lower
            or src.rsplit(".", 1)[0].lower() in answer_lower
        }
        cited_docs = [
            doc
            for doc in documents
            if isinstance(doc.metadata.get("page"), int)
            and (doc.metadata["page"] + 1) in cited_pages
            and (
                not mentioned_sources
                or str(doc.metadata.get("source") or "") in mentioned_sources
            )
        ]
        if cited_docs:
            fallback_filename = state.get("fallback_filename") or str(
                cited_docs[0].metadata.get("source") or "Document"
            )
            sources, source_citations = build_citations(
                cited_docs, fallback_filename
            )
            return {
                "answer": answer,
                "sources": sources,
                "source_citations": source_citations,
            }

    return {"answer": answer}


def fallback_node(_: RagState) -> RagState:
    """LangGraph node: return a standard fallback when no chunks matched."""
    return {"answer": NO_ANSWER_TEXT, "sources": [], "source_citations": []}


def build_rag_graph():
    """Compile the LangGraph retrieval-augmented generation workflow."""
    workflow = StateGraph(RagState)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("fallback", fallback_node)

    workflow.add_edge(START, "retrieve")
    workflow.add_conditional_edges(
        "retrieve",
        route_after_retrieval,
        {"generate": "generate", "fallback": "fallback"},
    )
    workflow.add_edge("generate", END)
    workflow.add_edge("fallback", END)
    return workflow.compile()


rag_graph = build_rag_graph()


def run_rag_pipeline(
    session_ids: list[uuid.UUID],
    question: str,
    chat_history: list[dict[str, str]] | None = None,
) -> RagState:
    """Execute the compiled LangGraph RAG workflow for a question."""
    payload: RagState = {
        "session_ids": session_ids,
        "question": question,
    }
    if chat_history:
        payload["chat_history"] = chat_history
    return rag_graph.invoke(payload)

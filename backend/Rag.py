"""PDF extraction, chunking, hybrid retrieval, and LangGraph RAG pipeline."""

import base64
import re
import uuid
from dataclasses import dataclass, field
from typing import Literal, TypedDict

import pymupdf
from fastapi import HTTPException
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph

try:
    from backend.llm import generate_answer, get_embeddings
except ImportError:
    from llm import generate_answer, get_embeddings

CHUNK_SIZE = 800
CHUNK_OVERLAP = 200
MAX_CONTEXT_CHUNKS = 7
NO_ANSWER_TEXT = "I couldn't find this information in the PDF."

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do",
    "does", "for", "from", "how", "i", "in", "is", "it", "me", "of", "on",
    "or", "please", "tell", "that", "the", "their", "these", "this", "to",
    "was", "were", "what", "when", "where", "which", "who", "why", "with",
}

SUMMARY_KEYWORDS = {
    "summarize", "summary", "overview", "key points", "main points",
    "highlights", "takeaways", "compare", "comparison", "outline",
}


@dataclass
class PDFSession:
    """Holds an indexed PDF vector store, raw chunks, and metadata."""

    vector_db: Chroma
    pdf_name: str
    page_count: int
    chunk_count: int
    chunks: list[Document] = field(default_factory=list)


class RagState(TypedDict, total=False):
    """Shared state passed through the LangGraph RAG workflow."""

    session_ids: list[uuid.UUID]
    question: str
    documents: list[Document]
    fallback_filename: str
    answer: str
    sources: list[int]
    source_citations: list[dict[str, object]]


pdf_sessions: dict[uuid.UUID, PDFSession] = {}


def _clean_page_text(text: str) -> str:
    """Fix line-wrap hyphenation and excessive whitespace in extracted PDF text."""
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf(pdf_bytes: bytes, filename: str) -> tuple[list[Document], str | None]:
    """Extract sorted, cleaned text from each page and render a page-1 thumbnail."""
    try:
        pdf_document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError, ValueError) as error:
        raise HTTPException(
            status_code=422, detail="The uploaded file is not a readable PDF."
        ) from error

    documents: list[Document] = []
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
            raw_text = page.get_text("text", sort=True)
            cleaned = _clean_page_text(raw_text)
            if cleaned:
                documents.append(
                    Document(
                        page_content=cleaned,
                        metadata={"page": page_number, "source": filename},
                    )
                )
    finally:
        pdf_document.close()

    return documents, thumbnail


def split_documents(documents: list[Document]) -> list[Document]:
    """Split extracted PDF pages into sentence-aware overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", " ", ""],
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


def _extract_query_terms(question: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", question.lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def _lexical_score(doc: Document, terms: list[str], raw_query: str) -> float:
    if not terms:
        return 0.0
    text_lower = doc.page_content.lower()
    source_lower = str(doc.metadata.get("source", "")).lower()
    hits = sum(1 for term in terms if term in text_lower or term in source_lower)
    ratio = hits / len(terms)
    phrase_bonus = 0.15 if len(raw_query) > 5 and raw_query.lower() in text_lower else 0.0
    return (ratio * 0.45) + phrase_bonus


def _is_broad_summary_query(question: str) -> bool:
    q_lower = question.lower()
    return any(keyword in q_lower for keyword in SUMMARY_KEYWORDS)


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
                semantic = 1.0 / (1.0 + max(0.0, float(distance)))
                scored.append((doc, semantic))
            return scored

    docs = session.vector_db.as_retriever(
        search_kwargs={"k": limit}
    ).invoke(question)
    return [
        (doc, 1.0 - (idx * 0.05))
        for idx, doc in enumerate(docs)
    ]


def retrieve_relevant_documents(
    session_ids: list[uuid.UUID],
    question: str,
) -> tuple[list[Document], list[PDFSession]]:
    """Retrieve and rerank chunks using hybrid semantic + lexical scoring."""
    sessions = [
        pdf_sessions[sid] for sid in session_ids if sid in pdf_sessions
    ]
    if not sessions:
        raise HTTPException(
            status_code=409,
            detail="Upload and process a PDF before asking a question.",
        )

    terms = _extract_query_terms(question)
    is_summary = _is_broad_summary_query(question)
    fetch_k = 8 if len(sessions) == 1 else 5

    candidates: dict[tuple[str, int, str], tuple[Document, float]] = {}

    def add_candidate(doc: Document, base_score: float) -> None:
        source = str(doc.metadata.get("source") or sessions[0].pdf_name)
        page = int(doc.metadata.get("page", 0))
        key = (source, page, doc.page_content[:120])
        lex = _lexical_score(doc, terms, question)
        combined = base_score + lex
        existing = candidates.get(key)
        if existing is None or combined > existing[1]:
            candidates[key] = (doc, combined)

    for session in sessions:
        for doc, sem_score in _fetch_session_candidates(session, question, fetch_k):
            add_candidate(doc, sem_score)

        # Include lexical matches from raw chunks when exact terms weren't top vector hits
        if terms and session.chunks:
            lexical_hits = []
            for chunk in session.chunks:
                lex = _lexical_score(chunk, terms, question)
                if lex >= 0.2:
                    lexical_hits.append((chunk, lex))
            lexical_hits.sort(key=lambda item: item[1], reverse=True)
            for chunk, lex in lexical_hits[:3]:
                add_candidate(chunk, 0.45 + lex)

        # For summary/overview questions, ensure opening and evenly spaced context is present
        if is_summary and session.chunks:
            total = len(session.chunks)
            sample_indices = sorted({0, total // 3, (2 * total) // 3, total - 1})
            for idx in sample_indices:
                add_candidate(session.chunks[idx], 0.55)

    ranked = sorted(candidates.values(), key=lambda item: item[1], reverse=True)
    if ranked and not is_summary:
        best_score = ranked[0][1]
        filtered = [
            doc
            for idx, (doc, score) in enumerate(ranked)
            if idx == 0 or score >= best_score * 0.6
        ]
    else:
        filtered = [doc for doc, _ in ranked]

    top_docs = filtered[:MAX_CONTEXT_CHUNKS]

    # Order selected chunks naturally by document and page for coherent LLM reading
    top_docs.sort(
        key=lambda d: (
            str(d.metadata.get("source", "")),
            int(d.metadata.get("page", 0)),
            int(d.metadata.get("chunk_index", 0)),
        )
    )
    return top_docs, sessions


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


def retrieve_node(state: RagState) -> RagState:
    """LangGraph node: retrieve relevant PDF chunks and build page citations."""
    documents, sessions = retrieve_relevant_documents(
        state["session_ids"], state["question"]
    )
    fallback_filename = (
        str(documents[0].metadata.get("source") or sessions[0].pdf_name)
        if documents
        else sessions[0].pdf_name
    )
    sources, source_citations = build_citations(documents, fallback_filename)
    return {
        "documents": documents,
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
    """LangGraph node: generate a grounded answer from retrieved chunks."""
    answer = generate_answer(state["question"], state["documents"])
    return {"answer": answer}


def fallback_node(_: RagState) -> RagState:
    """LangGraph node: return a standard fallback when no chunks matched."""
    return {"answer": NO_ANSWER_TEXT}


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
) -> RagState:
    """Execute the compiled LangGraph RAG workflow for a question."""
    return rag_graph.invoke(
        {
            "session_ids": session_ids,
            "question": question,
        }
    )

"""Vector embedding indexing and in-memory Chroma session management."""

import logging
import time
import uuid
from dataclasses import dataclass, field

from fastapi import HTTPException
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from .chunking import split_documents
from .extractor import load_pdf
from .monitoring import StageTimer, log_pipeline_event

try:
    from ..llm import (
        EMBEDDING_MODEL,
        LOCAL_EMBEDDING_MODEL,
        get_embedding_provider,
        get_embeddings,
        get_local_embeddings,
        is_quota_or_network_error,
    )
except ImportError:
    from llm import (
        EMBEDDING_MODEL,
        LOCAL_EMBEDDING_MODEL,
        get_embedding_provider,
        get_embeddings,
        get_local_embeddings,
        is_quota_or_network_error,
    )

logger = logging.getLogger(__name__)


@dataclass
class PDFSession:
    """Holds an indexed PDF vector store, raw chunks, and metadata."""

    vector_db: Chroma
    pdf_name: str
    page_count: int
    chunk_count: int
    chunks: list[Document] = field(default_factory=list)
    is_cosine: bool = False
    embedding_model_name: str = EMBEDDING_MODEL
    embedding_fn: Embeddings | None = None


pdf_sessions: dict[uuid.UUID, PDFSession] = {}


def _build_chroma_collection(
    chunks: list[Document],
    embedding: Embeddings,
) -> Chroma:
    """Create a fresh cosine-space Chroma collection for a document's chunks."""
    return Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        collection_name=f"document_{uuid.uuid4().hex}",
        collection_metadata={"hnsw:space": "cosine"},
    )


def _describe_embedding(embedding: Embeddings) -> str:
    return getattr(embedding, "repo_id", None) or getattr(
        embedding, "model", embedding.__class__.__name__
    )


def index_pdf(
    session_id: uuid.UUID,
    pdf_bytes: bytes,
    filename: str,
) -> dict[str, object]:
    """Extract, chunk, embed, and store a PDF under the given session ID."""
    timer = StageTimer()
    t0 = time.perf_counter()
    documents, thumbnail = load_pdf(pdf_bytes, filename)
    timer.record("extract_ms", time.perf_counter() - t0)
    if not documents:
        raise HTTPException(
            status_code=422,
            detail="No readable text found. This PDF may contain scanned images.",
        )

    t_chunk = time.perf_counter()
    chunks = split_documents(documents)
    timer.record("chunk_ms", time.perf_counter() - t_chunk)

    provider = get_embedding_provider()
    active_embedding = get_embeddings()
    active_name = _describe_embedding(active_embedding)

    t_embed = time.perf_counter()
    try:
        vector_db = _build_chroma_collection(chunks, active_embedding)
    except HTTPException:
        raise
    except Exception as error:
        if provider == "auto" and is_quota_or_network_error(error):
            logger.warning(
                "Primary embedding (%s) failed for '%s' (%s); falling back to local %s.",
                active_name,
                filename,
                error,
                LOCAL_EMBEDDING_MODEL,
            )
            active_embedding = get_local_embeddings()
            active_name = LOCAL_EMBEDDING_MODEL
            vector_db = _build_chroma_collection(chunks, active_embedding)
        else:
            raise HTTPException(
                status_code=502,
                detail=f"PDF embedding failed: {error}",
            ) from error
    timer.record("embed_ms", time.perf_counter() - t_embed)

    ocr_pages = sum(
        1 for d in documents if str(d.metadata.get("extraction_method", "")).startswith("ocr")
    )

    pdf_sessions[session_id] = PDFSession(
        vector_db=vector_db,
        pdf_name=filename,
        page_count=len(documents),
        chunk_count=len(chunks),
        chunks=chunks,
        is_cosine=True,
        embedding_model_name=active_name,
        embedding_fn=active_embedding,
    )
    metrics = timer.to_dict()
    log_pipeline_event(
        "rag_index",
        filename=filename,
        pages=len(documents),
        chunks=len(chunks),
        ocr_pages=ocr_pages,
        embedding_model=active_name,
        **metrics,
    )
    return {
        "filename": filename,
        "pages": len(documents),
        "chunks": len(chunks),
        "ocr_pages": ocr_pages,
        "thumbnail": thumbnail,
        "embedding_model": active_name,
        "metrics": metrics,
    }


def reindex_session_local(session_id: uuid.UUID) -> PDFSession | None:
    """Re-index an existing in-memory PDFSession with local BGE embeddings when API quota hits."""
    session = pdf_sessions.get(session_id)
    if session is None:
        return None
    local_emb = get_local_embeddings()
    vector_db = _build_chroma_collection(session.chunks, local_emb)
    updated = PDFSession(
        vector_db=vector_db,
        pdf_name=session.pdf_name,
        page_count=session.page_count,
        chunk_count=session.chunk_count,
        chunks=session.chunks,
        is_cosine=True,
        embedding_model_name=LOCAL_EMBEDDING_MODEL,
        embedding_fn=local_emb,
    )
    pdf_sessions[session_id] = updated
    logger.info(
        "Re-indexed session '%s' (%s) with local semantic embeddings (%s).",
        session_id,
        session.pdf_name,
        LOCAL_EMBEDDING_MODEL,
    )
    return updated


def has_pdf_session(session_id: uuid.UUID) -> bool:
    """Return True when an indexed vector session is active in memory."""
    return session_id in pdf_sessions


def delete_pdf_session(session_id: uuid.UUID) -> bool:
    """Remove an indexed PDF session if present."""
    return pdf_sessions.pop(session_id, None) is not None

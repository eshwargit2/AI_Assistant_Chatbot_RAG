"""Vector embedding indexing and in-memory Chroma session management."""

import uuid
from dataclasses import dataclass, field

from fastapi import HTTPException
from langchain_chroma import Chroma
from langchain_core.documents import Document

from .chunking import split_documents
from .extractor import load_pdf

try:
    from ..llm import get_embeddings
except ImportError:
    from llm import get_embeddings


@dataclass
class PDFSession:
    """Holds an indexed PDF vector store, raw chunks, and metadata."""

    vector_db: Chroma
    pdf_name: str
    page_count: int
    chunk_count: int
    chunks: list[Document] = field(default_factory=list)
    is_cosine: bool = False


pdf_sessions: dict[uuid.UUID, PDFSession] = {}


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


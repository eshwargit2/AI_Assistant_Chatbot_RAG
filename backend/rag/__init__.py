"""Modular RAG package exposing extraction, chunking, embedding, retrieval, and generation."""

from .chunking import CHUNK_OVERLAP, CHUNK_SIZE, split_documents
from .embedding import (
    PDFSession,
    delete_pdf_session,
    has_pdf_session,
    index_pdf,
    pdf_sessions,
)
from .extractor import load_pdf
from .generator import (
    NO_ANSWER_TEXT,
    RagState,
    build_citations,
    build_rag_graph,
    rag_graph,
    run_rag_pipeline,
)
from .retrieval import retrieve_relevant_documents

__all__ = [
    "CHUNK_OVERLAP",
    "CHUNK_SIZE",
    "NO_ANSWER_TEXT",
    "PDFSession",
    "RagState",
    "build_citations",
    "build_rag_graph",
    "delete_pdf_session",
    "has_pdf_session",
    "index_pdf",
    "load_pdf",
    "pdf_sessions",
    "rag_graph",
    "retrieve_relevant_documents",
    "run_rag_pipeline",
    "split_documents",
]


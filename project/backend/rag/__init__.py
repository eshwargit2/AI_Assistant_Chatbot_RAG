"""Modular RAG package exposing extraction, OCR, chunking, embedding, retrieval, reranking, and generation."""

from .calculator import compute_numeric_verification, safe_eval_math
from .chunking import CHUNK_OVERLAP, CHUNK_SIZE, split_documents
from .embedding import (
    PDFSession,
    delete_pdf_session,
    has_pdf_session,
    index_pdf,
    pdf_sessions,
    reindex_session_local,
)
from .extractor import load_pdf
from .generator import (
    NO_ANSWER_TEXT,
    RagState,
    build_citations,
    build_rag_graph,
    rag_graph,
    run_rag_pipeline,
    verify_claim_citations,
)
from .ocr import detect_ocr_backend, extract_page_text_with_ocr, is_page_sparse
from .reranker import LocalCrossEncoderReranker, get_reranker, is_reranker_enabled
from .retrieval import extract_project_ids, retrieve_relevant_documents, retrieve_with_project_rules

__all__ = [
    "CHUNK_OVERLAP",
    "CHUNK_SIZE",
    "LocalCrossEncoderReranker",
    "NO_ANSWER_TEXT",
    "PDFSession",
    "RagState",
    "build_citations",
    "build_rag_graph",
    "compute_numeric_verification",
    "delete_pdf_session",
    "detect_ocr_backend",
    "extract_page_text_with_ocr",
    "extract_project_ids",
    "get_reranker",
    "has_pdf_session",
    "index_pdf",
    "is_page_sparse",
    "is_reranker_enabled",
    "load_pdf",
    "pdf_sessions",
    "rag_graph",
    "reindex_session_local",
    "retrieve_relevant_documents",
    "retrieve_with_project_rules",
    "run_rag_pipeline",
    "safe_eval_math",
    "split_documents",
    "verify_claim_citations",
]

"""LangGraph RAG workflow, answer generation orchestration, and citation extraction."""

import re
import uuid
from typing import Literal, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from .retrieval import retrieve_relevant_documents

try:
    from ..llm import contextualize_question, generate_answer
except ImportError:
    from llm import contextualize_question, generate_answer

NO_ANSWER_TEXT = "I couldn't find this information in the PDF."

_PAGE_MENTION_RE = re.compile(
    r"\b(?:pages?|pp?\.?)\s*(\d+(?:\s*(?:,|and|&|-|to)\s*\d+)*)",
    re.IGNORECASE,
)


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


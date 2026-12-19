"""PostgreSQL persistence helpers for uploaded PDF metadata and binary files."""

from __future__ import annotations

import time

import psycopg

from .connection import get_connection


def save_user_document(
    *,
    doc_id: str,
    user_id: str,
    conversation_id: str | None,
    name: str,
    size_bytes: int,
    page_count: int | None,
    chunk_count: int | None,
    access_scope: str,
    status: str,
    error: str | None,
    thumbnail: str | None,
    file_bytes: bytes | None,
) -> None:
    """Persist an uploaded PDF file and its metadata to Supabase."""
    now = time.time() * 1000.0
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO pdf_documents (
                id, user_id, conversation_id, name, size_bytes,
                page_count, chunk_count, access_scope, status,
                error, thumbnail, file_bytes, created_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET
                conversation_id = EXCLUDED.conversation_id,
                name = EXCLUDED.name,
                size_bytes = EXCLUDED.size_bytes,
                page_count = EXCLUDED.page_count,
                chunk_count = EXCLUDED.chunk_count,
                access_scope = EXCLUDED.access_scope,
                status = EXCLUDED.status,
                error = EXCLUDED.error,
                thumbnail = COALESCE(EXCLUDED.thumbnail, pdf_documents.thumbnail),
                file_bytes = COALESCE(EXCLUDED.file_bytes, pdf_documents.file_bytes)
            """,
            (
                doc_id,
                user_id,
                conversation_id,
                name,
                size_bytes,
                page_count,
                chunk_count,
                access_scope,
                status,
                error,
                thumbnail,
                psycopg.Binary(file_bytes) if file_bytes is not None else None,
                now,
            ),
        )
        conn.commit()


def query_user_documents(
    conn: psycopg.Connection, user_id: str
) -> list[dict[str, object]]:
    """Query document metadata and thumbnails for user_id on an open connection."""
    rows = conn.execute(
        """
        SELECT id, conversation_id, name, size_bytes, page_count,
               chunk_count, access_scope, status, error, thumbnail,
               (file_bytes IS NOT NULL) AS has_file, created_at
        FROM pdf_documents
        WHERE user_id = %s
        ORDER BY created_at ASC
        """,
        (user_id,),
    ).fetchall()

    return [
        {
            "id": row["id"],
            "name": row["name"],
            "size": row["size_bytes"],
            "pages": row["page_count"],
            "chunks": row["chunk_count"],
            "accessScope": row["access_scope"],
            "conversationId": row["conversation_id"],
            "status": row["status"],
            "error": row["error"],
            "thumbnail": row["thumbnail"],
            "hasFile": bool(row["has_file"]),
            "createdAt": int(row["created_at"]),
        }
        for row in rows
    ]


def list_user_documents(user_id: str) -> list[dict[str, object]]:
    """Return document metadata and thumbnails (excluding raw PDF binary)."""
    with get_connection() as conn:
        return query_user_documents(conn, user_id)


def get_user_document_file(
    user_id: str, doc_id: str
) -> dict[str, object] | None:
    """Fetch stored PDF binary bytes owned by user_id."""
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT id, name, file_bytes
            FROM pdf_documents
            WHERE id = %s AND user_id = %s
            """,
            (doc_id, user_id),
        ).fetchone()
    if row is None or row["file_bytes"] is None:
        return None
    return {"id": row["id"], "name": row["name"], "file_bytes": bytes(row["file_bytes"])}


def get_authorized_document_metadata(
    user_id: str, doc_ids: list[str]
) -> list[dict[str, str]]:
    """Fetch owned PDF IDs and names (without file_bytes) for fast session checks."""
    if not doc_ids:
        return []
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, name
            FROM pdf_documents
            WHERE user_id = %s AND id = ANY(%s)
            """,
            (user_id, doc_ids),
        ).fetchall()
    return [{"id": str(row["id"]), "name": str(row["name"])} for row in rows]


def get_authorized_documents(
    user_id: str, doc_ids: list[str]
) -> list[dict[str, object]]:
    """Fetch owned PDF records (with file_bytes) for RAG session authorization."""
    if not doc_ids:
        return []
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, name, file_bytes
            FROM pdf_documents
            WHERE user_id = %s AND id = ANY(%s)
            """,
            (user_id, doc_ids),
        ).fetchall()
    return [
        {
            "id": row["id"],
            "name": row["name"],
            "file_bytes": bytes(row["file_bytes"]) if row["file_bytes"] is not None else None,
        }
        for row in rows
    ]


def update_document_scope(
    user_id: str,
    doc_id: str,
    access_scope: str,
    conversation_id: str | None,
) -> bool:
    """Update a PDF's access scope and owning conversation in Supabase."""
    with get_connection() as conn:
        cur = conn.execute(
            """
            UPDATE pdf_documents
            SET access_scope = %s, conversation_id = %s
            WHERE id = %s AND user_id = %s
            """,
            (access_scope, conversation_id, doc_id, user_id),
        )
        conn.commit()
        return cur.rowcount > 0


def delete_user_document(user_id: str, doc_id: str) -> bool:
    """Delete a PDF owned by user_id from Supabase."""
    with get_connection() as conn:
        cur = conn.execute(
            "DELETE FROM pdf_documents WHERE id = %s AND user_id = %s",
            (doc_id, user_id),
        )
        conn.commit()
        return cur.rowcount > 0


def clear_user_documents(user_id: str) -> list[str]:
    """Delete all PDFs for user_id and return removed IDs."""
    with get_connection() as conn:
        rows = conn.execute(
            "DELETE FROM pdf_documents WHERE user_id = %s RETURNING id",
            (user_id,),
        ).fetchall()
        conn.commit()
        return [row["id"] for row in rows]


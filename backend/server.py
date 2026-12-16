"""FastAPI entrypoint for the Pagewise PDF RAG API and static frontend."""

import uuid
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:
    from backend import Rag, llm
except ImportError:
    import Rag
    import llm

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"
FRONTEND_ASSETS_DIR = FRONTEND_DIST_DIR / "assets"
FRONTEND_FILE = FRONTEND_DIST_DIR / "index.html"
MAX_PDF_BYTES = 20 * 1024 * 1024

app = FastAPI(title="PDF RAG Chatbot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_ASSETS_DIR.is_dir():
    app.mount(
        "/assets",
        StaticFiles(directory=FRONTEND_ASSETS_DIR),
        name="frontend-assets",
    )


class QuestionRequest(BaseModel):
    session_id: uuid.UUID | None = None
    session_ids: list[uuid.UUID] | None = None
    question: str = Field(min_length=1, max_length=2000)


@app.get("/", include_in_schema=False, response_model=None)
def home() -> FileResponse | JSONResponse:
    """Serve the built frontend app or return API status."""
    if FRONTEND_FILE.is_file():
        return FileResponse(FRONTEND_FILE)
    return JSONResponse(
        {
            "status": "ok",
            "message": "PDF RAG Chatbot API is running. Build frontend/dist or start the Vite dev server.",
        }
    )


@app.get("/api/health")
def health() -> dict[str, object]:
    """Health check endpoint reporting server and API key readiness."""
    return {
        "status": "ok",
        "gemini_configured": llm.is_api_key_configured(),
    }


@app.post("/api/upload")
async def upload_pdf(
    session_id: uuid.UUID = Form(...),
    file: UploadFile = File(...),
) -> dict[str, object]:
    """Validate, extract, and index an uploaded PDF document."""
    try:
        filename = Path(file.filename or "document.pdf").name
        if Path(filename).suffix.lower() != ".pdf":
            raise HTTPException(
                status_code=415, detail="Please upload a PDF file."
            )

        pdf_bytes = await file.read(MAX_PDF_BYTES + 1)
        if len(pdf_bytes) > MAX_PDF_BYTES:
            raise HTTPException(
                status_code=413,
                detail="The PDF is too large. Maximum upload size is 20 MB.",
            )

        return Rag.index_pdf(session_id, pdf_bytes, filename)
    finally:
        await file.close()


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: uuid.UUID) -> dict[str, bool]:
    """Delete an indexed PDF session from memory."""
    return {"removed": Rag.delete_pdf_session(session_id)}


@app.post("/api/ask")
def ask_question(request: QuestionRequest) -> dict[str, object]:
    """Answer a question using chunks retrieved from authorized PDF sessions."""
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Enter a question.")

    target_ids: list[uuid.UUID] = []
    if request.session_id is not None:
        target_ids.append(request.session_id)
    if request.session_ids:
        for sid in request.session_ids:
            if sid not in target_ids:
                target_ids.append(sid)

    result = Rag.run_rag_pipeline(target_ids, question)
    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "source_citations": result["source_citations"],
        "filename": result["fallback_filename"],
    }


@app.get("/{full_path:path}", include_in_schema=False, response_model=None)
def spa_fallback(full_path: str) -> FileResponse | JSONResponse:
    """Serve the React SPA for client-side routes like /dashboard, /upload, /chat."""
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API endpoint not found.")
    if FRONTEND_FILE.is_file():
        return FileResponse(FRONTEND_FILE)
    return JSONResponse(
        {
            "status": "ok",
            "message": "PDF RAG Chatbot API is running. Build frontend/dist or start the Vite dev server.",
        }
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)

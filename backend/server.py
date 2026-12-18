"""FastAPI entrypoint for the PDFture.chat AI API, router registration, and static frontend."""

import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

try:
    from backend.llm import get_local_embeddings
    from backend.rag import get_reranker, is_reranker_enabled
    from backend.routes import register_routes
except ImportError:
    from llm import get_local_embeddings
    from rag import get_reranker, is_reranker_enabled
    from routes import register_routes

logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"
FRONTEND_ASSETS_DIR = FRONTEND_DIST_DIR / "assets"
FRONTEND_FILE = FRONTEND_DIST_DIR / "index.html"


def _warmup_local_models() -> None:
    """Pre-load local ONNX embeddings and Cross-Encoder in the background at startup."""
    try:
        get_local_embeddings().embed_query("warmup")
        if is_reranker_enabled():
            get_reranker()._ensure_loaded()
        logger.info("Local ONNX embedding and reranker models warmed up.")
    except Exception as exc:
        logger.debug("Background model warmup skipped: %s", exc)


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=_warmup_local_models, daemon=True).start()
    yield


app = FastAPI(title="PDFture.chat AI API", lifespan=lifespan)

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

register_routes(app)


@app.get("/", include_in_schema=False, response_model=None)
def home() -> FileResponse | JSONResponse:
    """Serve the built frontend app or return API status."""
    if FRONTEND_FILE.is_file():
        return FileResponse(FRONTEND_FILE)
    return JSONResponse(
        {
            "status": "ok",
            "message": "PDFture.chat AI API is running. Build frontend/dist or start the Vite dev server.",
        }
    )


@app.get("/{full_path:path}", include_in_schema=False, response_model=None)
def spa_fallback(full_path: str) -> FileResponse | JSONResponse:
    """Serve the React SPA or public assets for client-side routes."""
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API endpoint not found.")
    if full_path:
        dist_root = FRONTEND_DIST_DIR.resolve()
        candidate = (dist_root / full_path).resolve()
        if candidate.is_relative_to(dist_root) and candidate.is_file():
            return FileResponse(candidate)
    if FRONTEND_FILE.is_file():
        return FileResponse(FRONTEND_FILE)
    return JSONResponse(
        {
            "status": "ok",
            "message": "PDFture.chat AI API is running. Build frontend/dist or start the Vite dev server.",
        }
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)

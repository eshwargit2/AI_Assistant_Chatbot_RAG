# PDFture.chat AI

PDFture.chat AI is a full-stack AI PDF document assistant built with **React**, **FastAPI**, **LangGraph**, **Chroma**, **Google Gemini**, **local ONNX models**, and **Supabase PostgreSQL**. Users can register and sign in securely, upload PDFs with conversation-scoped or workspace-wide access controls, inspect documents side-by-side in a split-screen reader, and ask grounded questions with verified page citations and supporting snippets.

---

## Key Features

- **Database-Backed Authentication**: Registration with live password-strength verification (`Weak`, `Medium`, `Strong`), a 3D rotating Register/Login card, PBKDF2-SHA256 salted password hashing, and signed tokens validated directly against Supabase `users`.
- **Scoped PDF Privacy Controls**:
  - **Only This Conversation**: Locks confidential PDFs strictly to a selected chat thread.
  - **All Conversations**: Shares reference PDFs across every chat in your library, with confirmation safeguards before switching a private document to shared.
- **Full Supabase Persistence**: Uses a pooled `psycopg` connection (`LifoQueue`) with enforced SSL to store user accounts, conversations, ordered chat messages, rendered page-1 thumbnails, and raw PDF binaries (`BYTEA`) in Supabase PostgreSQL.
- **LangGraph Retrieval, Reranking & Grounded Answers**:
  - Table-aware PyMuPDF extraction with selective OCR fallback (`rag/ocr.py` supporting PyMuPDF Tesseract, `pytesseract`, or `rapidocr-onnxruntime`).
  - Sentence-aware `RecursiveCharacterTextSplitter` (`1000` chunk size, `220` overlap).
  - Local-first 384-dim ONNX embeddings (`BAAI/bge-small-en-v1.5` via `Xenova/bge-small-en-v1.5`) by default, with optional `auto` or `gemini` (`models/gemini-embedding-001`) modes.
  - Hybrid cosine vector + BM25 RRF retrieval with selective neighbor expansion and project-ID rules.
  - Local ONNX Cross-Encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`) with background startup warmup.
  - Safe AST math & Python numerical verification (`rag/calculator.py`).
  - Claim-level citation verification with supporting snippets and a compiled LangGraph workflow (`retrieve` -> `generate` or `fallback`) powered by **`gemini-3.1-flash-lite`** (configurable via `GEMINI_CHAT_MODEL`).
- **Split-Screen Workspace & Source Highlighting**: Drag-to-resize PDF pane, full-screen chat or maximized PDF view, mobile tab switcher with full-tab PDF viewer, multi-PDF vs. selected-PDF search scope toggle, clickable page citations that jump to `#page=N` with highlighted supporting excerpts, inline message edit/resend/delete controls, first-page PDF Library cards, centered **Indexing Queue** progress modal, and light/dark themes.
- **Monitoring & Upload Validation**: Structured stage-latency (`extract_ms`, `chunk_ms`, `embed_ms`, `retrieve_ms`, `generate_ms`, `total_ms`) and Gemini token usage tracking (`rag/monitoring.py`), plus strict upload validation (`.pdf` extension, non-empty, max **20 MB**, and `%PDF-` magic header check).

---

## Documentation & Demo Assets

- **Architecture & Workflow Diagram**: [Architecture_workflow_diagram.png](documentation/Architecture_workflow_diagram.png)
- **Project Structure Diagram**: [Project_Structure.png](documentation/Project_Structure.png)
- **Project Documentation**: [Project_Documentation.pdf](documentation/Project_Documentation.pdf)
- **Installation Guide**: [Installation.docx](documentation/Installation.docx)
- **Sample Data & Verified Outputs**: [`sample_data/data.pdf`](sample_data/data.pdf) and [`sample_data/results.txt`](sample_data/results.txt)
- **Demo Video**: `demo/Demo.mp4` *(local demo recording, when present)*

---

## Project Structure

```text
Project/
├── README.md                                 # Root repository guide
├── demo/
│   └── Demo.mp4                              # Recorded walkthrough demo (local)
├── documentation/
│   ├── Architecture_workflow_diagram.png     # Visual architecture & workflow diagram
│   ├── Installation.docx                     # Installation guide
│   ├── Project_Documentation.pdf             # Full project documentation
│   └── Project_Structure.png                 # Visual repository structure diagram
├── sample_data/
│   ├── data.pdf                              # Sample 8-page PDF (NexaCore Technologies)
│   └── results.txt                           # Sample Q&A test outputs for data.pdf
└── project/
    ├── README.md                             # App-level README copy
    ├── backend/
    │   ├── .env.example                      # Environment variable template
    │   ├── requirements.txt                  # Python dependencies
    │   ├── __init__.py                       # Backend package marker
    │   ├── server.py                         # FastAPI entrypoint, model warmup, CORS & SPA fallback
    │   ├── schemas.py                        # Shared Pydantic request/payload models
    │   ├── auth/                             # Authentication package
    │   │   ├── __init__.py                   # Exports auth helpers & user flows
    │   │   ├── security.py                   # Password strength checks, PBKDF2 hashing & tokens
    │   │   └── users.py                      # User registration & login against Supabase
    │   ├── db/                               # Supabase PostgreSQL persistence package
    │   │   ├── __init__.py                   # Exports DB connection & CRUD helpers
    │   │   ├── connection.py                 # URL normalization, connection pool & init_db
    │   │   ├── documents.py                  # PDF metadata & BYTEA binary CRUD
    │   │   └── conversations.py              # Conversations, chat messages & workspace hydration
    │   ├── llm/                              # Google Gemini LLM & local semantic embeddings
    │   │   ├── __init__.py                   # Exports Gemini clients, local BGE, prompts & cleaners
    │   │   ├── client.py                     # API key loading, EMBEDDING_PROVIDER & cached clients
    │   │   ├── local_embeddings.py           # Offline ONNX BAAI/bge-small-en-v1.5 (384-dim)
    │   │   ├── prompts.py                    # Grounded Q&A/contextualize prompts & follow-ups
    │   │   ├── formatter.py                  # Plain-text response cleaning & content extraction
    │   │   └── service.py                    # Query contextualization, generation & token tracking
    │   ├── rag/                              # Modular LangGraph RAG pipeline
    │   │   ├── __init__.py                   # Public RAG pipeline exports
    │   │   ├── extractor.py                  # PyMuPDF text/table extraction, OCR hook & thumbnail
    │   │   ├── ocr.py                        # Sparse page detection & Tesseract/RapidOCR hooks
    │   │   ├── chunking.py                   # Sentence-aware overlapping splitter (1000/220)
    │   │   ├── embedding.py                  # Chroma vector indexing, fallback & PDFSession store
    │   │   ├── retrieval.py                  # Hybrid vector + BM25 RRF & neighbor expansion
    │   │   ├── reranker.py                   # Local ONNX Cross-Encoder (ms-marco-MiniLM-L-6-v2)
    │   │   ├── calculator.py                 # Safe AST math & verified numeric comparisons
    │   │   ├── monitoring.py                 # Stage latency timers, token usage & logging
    │   │   └── generator.py                  # LangGraph workflow, citation verification & snippets
    │   └── routes/                           # Modular FastAPI API routes
    │       ├── __init__.py                   # Aggregates & registers all API routers
    │       ├── deps.py                       # Token dependency & session cleanup helpers
    │       ├── health.py                     # GET /api/health readiness endpoint
    │       ├── auth_routes.py                # POST /api/auth/register & /api/auth/login
    │       ├── workspace.py                  # GET /api/workspace user hydration
    │       ├── documents.py                  # Upload validation, preview stream, scope & deletion
    │       ├── conversations.py              # Conversation sync & deletion endpoints
    │       └── chat.py                       # POST /api/ask RAG Q&A endpoint with metrics
    └── frontend/
        ├── eslint.config.js                  # ESLint configuration
        ├── index.html                        # HTML shell entry
        ├── package.json                      # Frontend dependencies & Vite scripts
        ├── vite.config.js                    # Vite + Tailwind CSS v4 + /api proxy to :8000
        ├── public/                           # Static icons (app-icon.png, favicon.svg, icons.svg)
        └── src/
            ├── App.jsx                       # Router, auth guard & global modal host
            ├── api.js                        # Fetch API client with Bearer token headers
            ├── index.css                     # Tailwind CSS & global theme styles
            ├── main.jsx                      # React root mount
            ├── assets/                       # UI images & brand/icon assets
            │   ├── app-icon.png
            │   ├── hero.png
            │   ├── pdf-icon.png
            │   ├── react.svg
            │   ├── vite.svg
            │   └── images/                   # ai_chatbot_icon.png, pdf_icon.png
            ├── context/                      # Global workspace state & Supabase sync
            │   ├── WorkspaceContext.jsx      # WorkspaceProvider managing auth, PDFs & chats
            │   └── useWorkspace.js           # Context consumer hook
            ├── components/                   # Reusable layout, auth & upload UI components
            │   ├── AppLayout.jsx             # Sidebar navigation & responsive shell
            │   ├── AuthModal.jsx             # 3D rotating Register/Login modal with strength meter
            │   ├── ConfirmDeleteModal.jsx    # Confirmation dialog for deletions
            │   ├── ConfirmPublicModal.jsx    # Safeguard dialog before sharing private PDFs
            │   ├── Icon.jsx                  # SVG icon wrapper component
            │   ├── UploadProcessPopup.jsx    # Centered indexing queue progress modal
            │   └── UploadScopeModal.jsx      # Private vs. shared PDF access scope selector
            └── pages/                        # Route-level application views
                ├── HomePage.jsx              # Landing & feature overview page
                ├── DashboardPage.jsx         # Workspace summary & quick actions
                ├── PdfUploadPage.jsx         # Drag-and-drop PDF upload page
                ├── ChatPage.jsx              # Split-screen PDF reader, page jump & AI chat
                ├── ConversationsPage.jsx     # Saved conversation history list
                └── PdfLibraryPage.jsx        # Uploaded PDF cards, scope controls & preview
```

### Folder Responsibilities Summary

- **`project/backend/`**: Separates HTTP routing (`routes/`, `schemas.py`, `server.py`), authentication (`auth/`), pooled PostgreSQL storage (`db/`), Gemini LLM & local BGE embeddings (`llm/`), and the multi-stage LangGraph RAG workflow with OCR, reranking, numeric verification & monitoring (`rag/`).
- **`project/frontend/`**: Organizes API communication (`src/api.js`), shared state synchronization (`src/context/`), reusable modals/layout (`src/components/`), static/visual assets (`public/`, `src/assets/`), and route pages (`src/pages/`).
- **`documentation/` & `sample_data/`**: Provides architecture/structure diagrams, installation and project documentation, and a ready-to-test sample PDF with expected Q&A outputs.

---

## Architecture & Workflow Diagrams

### System Architecture

```mermaid
flowchart LR
    Client["React 19 + Vite SPA (project/frontend/src)"] -->|"/api/* (JSON + Multipart)"| API["FastAPI Server (server.py + routes/)"]
    API -->|"Register / Login / Verify"| Auth["Auth Package (auth/)"]
    API -->|"Users, Chats & PDF Binaries"| DB[("Supabase PostgreSQL (db/)")]
    API -->|"Upload & Q&A"| RAG["LangGraph RAG Package (rag/)"]
    RAG -->|"Text, Tables, OCR & Thumbnail"| PyMuPDF["Extractor + OCR (rag/extractor.py + ocr.py)"]
    RAG -->|"Split & Vector Search"| Chroma[("Chroma Store (rag/chunking.py + embedding.py)")]
    RAG -->|"BM25 + RRF + Cross-Encoder"| Retrieval["Retrieval & Reranker (rag/retrieval.py + reranker.py)"]
    RAG -->|"Math Check, Citations & Graph"| Generator["Calculator & LangGraph (rag/calculator.py + generator.py)"]
    RAG -->|"Chat LLM & Embeddings"| Gemini["LLM & Local BGE Package (llm/)"]
```

### PDF Indexing & Question-Answering Workflow

```mermaid
flowchart TD
    Upload["User Uploads PDF + Chooses Scope (Private or Shared)"] --> Parse["rag/extractor.py + ocr.py Extract Text, Tables & Page 1 JPEG"]
    Parse --> Split["rag/chunking.py Splits into Chunks (1000 chars, 220 overlap)"]
    Split --> Embed["rag/embedding.py Embeds Chunks (local BGE-small-en-v1.5 or Gemini) into Chroma"]
    Embed --> Persist["db/documents.py Saves Metadata, Thumbnail & PDF Bytes to Supabase"]
    Persist --> Ask["User Asks Question in Chat (All PDFs or Selected PDF)"]
    Ask --> AuthCheck["routes/deps.py + auth/ Verify Token & Session Ownership"]
    AuthCheck --> EnsureLoaded{"Vector Session in Memory?"}
    EnsureLoaded -->|"No (e.g. Server Restart)"| Rehydrate["Re-index Stored PDF Bytes from Supabase"]
    EnsureLoaded -->|"Yes"| Retrieve["rag/retrieval.py + reranker.py Hybrid Vector + BM25 RRF + Cross-Encoder"]
    Rehydrate --> Retrieve
    Retrieve -->|"Relevant Chunks Found"| Generate["rag/generator.py + calculator.py + llm/ Generate Grounded Answer & Verified Citations"]
    Retrieve -->|"No Match / Clarification"| Fallback["rag/generator.py Return Clarification or Not-Found Fallback"]
```

---

## Setup and Execution Instructions

### Prerequisites

- **Python**: `3.10+`
- **Node.js & npm**: Node.js `18+` (recommended `20+`)
- **Google Gemini API Key**: From Google AI Studio
- **Supabase PostgreSQL Connection String**: From your Supabase project settings (`Database -> Connection string -> URI`)
- **OCR Backend (Optional)**: For scanned image-only PDFs, install Tesseract (`tessdata` / `TESSDATA_PREFIX`), `pytesseract`, or `rapidocr-onnxruntime` on the host.

### 1. Configure Environment Variables

From the repository root (`Project/`), create `project/backend/.env` from the example template:

```powershell
Copy-Item project\backend\.env.example project\backend\.env
```

Edit `project/backend/.env` with your credentials (URL-encoding of special characters like `@` in passwords is also handled automatically by `db/connection.py`):

```env
GOOGLE_API_KEY=your_gemini_api_key_here
DATABASE_URL=postgresql://postgres:your_db_password@your_supabase_host:5432/postgres?sslmode=require
# Optional configuration (shown with defaults):
# EMBEDDING_PROVIDER=local           # local (fast BGE-small-en-v1.5), auto, or gemini
# GEMINI_CHAT_MODEL=gemini-3.1-flash-lite
# GEMINI_MAX_OUTPUT_TOKENS=1536
# ENABLE_RERANKER=true               # Cross-Encoder reranker (Xenova/ms-marco-MiniLM-L-6-v2)
```

> Database tables (`users`, `conversations`, `chat_messages`, and `pdf_documents`) are created automatically on first connection via `db.init_db()`.

### 2. Backend Setup & Execution

From the repository root (`Project/`):

```powershell
python -m venv project\backend\venv
project\backend\venv\Scripts\python.exe -m pip install -r project\backend\requirements.txt
cd project\backend
.\venv\Scripts\python.exe -m uvicorn server:app --reload --host 127.0.0.1 --port 8000
```

Verify the backend health check in a browser or terminal:

```text
GET http://127.0.0.1:8000/api/health
```

> On startup, `server.py` warms up the local ONNX embedding (`Xenova/bge-small-en-v1.5`) and Cross-Encoder reranker (`Xenova/ms-marco-MiniLM-L-6-v2`) models in a background thread. First run downloads the quantized ONNX files to the local HuggingFace cache.

### 3. Frontend Setup & Execution

In a second terminal from the repository root (`Project/`):

```powershell
cd project\frontend
npm install
npm run dev
```

Open **`http://localhost:5173`** in your browser. Vite automatically proxies all `/api/*` requests to `http://127.0.0.1:8000`.

### 4. Production Build (Optional Single-Server Mode)

To serve the built React app directly from FastAPI on port `8000`:

```powershell
cd project\frontend
npm run lint
npm run build
cd ..\backend
.\venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
```

---

## API Overview

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Reports API, Gemini key, and Supabase DB readiness |
| `POST` | `/api/auth/register` | Validates name, email, and non-weak password; creates user |
| `POST` | `/api/auth/login` | Strictly verifies user credentials and returns signed token |
| `GET` | `/api/workspace` | Hydrates authenticated user profile, PDFs, and chat history |
| `POST` | `/api/upload` | Validates PDF extension/size (max 20 MB)/`%PDF-` header, extracts text (with OCR fallback), indexes into Chroma, and saves to Supabase |
| `GET` | `/api/documents/{doc_id}/file` | Streams stored PDF bytes inline for browser viewing |
| `PATCH` | `/api/documents/{doc_id}` | Updates document access scope (`conversation` or `all`) |
| `DELETE` | `/api/documents/{doc_id}` | Deletes PDF from Supabase and Chroma memory |
| `DELETE` | `/api/documents` | Deletes all PDFs owned by the signed-in user |
| `DELETE` | `/api/sessions/{session_id}` | Deletes an indexed PDF session from memory and Supabase |
| `PUT` | `/api/conversations/{conv_id}` | Saves or updates a conversation and its ordered messages |
| `DELETE` | `/api/conversations/{conv_id}` | Deletes a conversation, messages, and private PDFs |
| `POST` | `/api/ask` | Runs LangGraph RAG pipeline across authorized PDFs (lazy-hydrating from Supabase if needed), returning answer, verified citations, snippets & metrics |

---

## Sample Data & Verified Responses

You can test the application immediately by uploading [`sample_data/data.pdf`](sample_data/data.pdf) (`Company_Evaluation_Report_8_Pages.pdf`, a fictional 8-page report for **NexaCore Technologies**). The excerpts below are taken from [`sample_data/results.txt`](sample_data/results.txt):

| Test Question | Generated Response | Citation |
| :--- | :--- | :--- |
| What is the name of the company? | Hello! The name of the company is NexaCore Technologies (`Company_Evaluation_Report_8_Pages.pdf`, Page 1). | Page 1 |
| What was the company's revenue in FY2025? | In the fictional FY2025 case, NexaCore reported revenue of I48 crore (`Company_Evaluation_Report_8_Pages.pdf`, Page 2). | Page 2 |
| Compare FY2024 and FY2025 revenue and operating margins. | In the fictional FY2025 case, NexaCore reported revenue of I48 crore, compared with I42 crore in FY2024, representing year-over-year growth of approximately 14.3% (Page 2). Additionally, the operating margin was 12% in FY2025, compared with 10.5% in FY2024, with the improvement attributed to better project utilization and reduced rework (Page 2). | Page 2 |
| Explain the SWOT analysis of NexaCore Technologies. | Summarizes **Strengths**, **Weaknesses**, **Opportunities**, and **Threats** directly from the report (full text in [`sample_data/results.txt`](sample_data/results.txt)). | Page 7 |
| What is the company's exact market valuation? | I'm sorry, but I couldn't find the requested information in the uploaded document. Please try asking a question related to the available document content. | — |

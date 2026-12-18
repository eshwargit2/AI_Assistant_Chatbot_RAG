# PDFture.chat AI

PDFture.chat AI is a full-stack AI PDF document assistant built with **React**, **FastAPI**, **LangGraph**, **Chroma**, **Google Gemini**, and **Supabase PostgreSQL**. Users can register and sign in securely, upload PDFs with conversation-scoped or workspace-wide access controls, inspect documents side-by-side in a split-screen reader, and ask grounded questions with verified page citations.

---

## Key Features

- **Database-Backed Authentication**: Registration with live password-strength verification (`Weak`, `Medium`, `Strong`), a 3D rotating Register/Login card, PBKDF2-SHA256 salted password hashing, and signed tokens validated directly against Supabase `users`.
- **Scoped PDF Privacy Controls**:
  - **Only This Conversation**: Locks confidential PDFs strictly to a selected chat thread.
  - **All Conversations**: Shares reference PDFs across every chat in your library, with confirmation safeguards before switching a private document to shared.
- **Full Supabase Persistence**: Stores user accounts, conversations, ordered chat messages, rendered page-1 thumbnails, and raw PDF binaries (`BYTEA`) in Supabase PostgreSQL.
- **LangGraph Retrieval & Grounded Answers**: Uses PyMuPDF text extraction, `RecursiveCharacterTextSplitter` (`1000` chunk size, `220` overlap), Gemini embeddings (`models/gemini-embedding-001`), hybrid semantic + lexical reranking (vector similarity + BM25 RRF), and a compiled LangGraph workflow (`retrieve` -> `generate` or `fallback`) powered by `gemini-3.5-flash-lite`.
- **Split-Screen Workspace & Responsive UI**: Drag-to-resize PDF pane, full-screen chat or maximized PDF view, mobile tab switcher with full-tab PDF viewer, ChatGPT-style inline message edit/resend/delete controls, first-page PDF Library cards, centered **Indexing Queue** progress modal, and light/dark themes.

---

## Project Structure

```text
Project/
├── README.md
├── backend/
│   ├── .env.example                  # Environment variable template
│   ├── requirements.txt              # Python dependencies
│   ├── __init__.py                   # Backend package marker
│   ├── server.py                     # FastAPI entrypoint, CORS, router mounting & SPA fallback
│   ├── schemas.py                    # Shared Pydantic request/payload models
│   ├── auth/                         # Authentication package
│   │   ├── __init__.py               # Exports auth helpers & user flows
│   │   ├── security.py               # Password strength checks, PBKDF2 hashing & HMAC tokens
│   │   └── users.py                  # User registration & login against Supabase
│   ├── db/                           # Supabase PostgreSQL persistence package
│   │   ├── __init__.py               # Exports DB connection & CRUD helpers
│   │   ├── connection.py             # Database URL normalization, connection context & init_db
│   │   ├── documents.py              # PDF metadata & BYTEA binary CRUD
│   │   └── conversations.py          # Conversations, chat messages & workspace hydration
│   ├── llm/                          # Google Gemini LLM & embedding package
│   │   ├── __init__.py               # Exports Gemini clients, prompts & cleaners
│   │   ├── client.py                 # API key loading & cached Gemini LLM/embedding clients
│   │   ├── prompts.py                # Answer/contextualize prompts & history formatting
│   │   ├── formatter.py              # Plain-text response cleaning & content extraction
│   │   └── service.py                # Query contextualization & grounded answer generation
│   ├── rag/                          # Modular LangGraph RAG pipeline
│   │   ├── __init__.py               # Public RAG pipeline exports
│   │   ├── extractor.py              # PyMuPDF text/table extraction, reflow & page-1 thumbnail
│   │   ├── chunking.py               # Sentence-aware overlapping document splitter
│   │   ├── embedding.py              # Chroma vector indexing & PDFSession registry
│   │   ├── retrieval.py              # Hybrid vector + BM25 RRF retrieval & neighbor expansion
│   │   └── generator.py              # LangGraph workflow (retrieve -> generate/fallback) & citations
│   └── routes/                       # Modular FastAPI API routes
│       ├── __init__.py               # Aggregates & registers all API routers
│       ├── deps.py                   # Bearer/query token dependency & session cleanup helpers
│       ├── health.py                 # GET /api/health readiness endpoint
│       ├── auth_routes.py            # POST /api/auth/register & /api/auth/login
│       ├── workspace.py              # GET /api/workspace user hydration
│       ├── documents.py              # Upload, preview streaming, scope update & document deletion
│       ├── conversations.py          # Conversation sync & deletion endpoints
│       └── chat.py                   # POST /api/ask RAG Q&A endpoint
└── frontend/
    ├── eslint.config.js              # ESLint configuration
    ├── index.html                    # HTML shell entry
    ├── package.json                  # Frontend dependencies & Vite scripts
    ├── vite.config.js                # Vite + Tailwind CSS v4 + /api proxy to :8000
    ├── public/                       # Static icons (app-icon.png, favicon.svg, icons.svg)
    └── src/
        ├── App.jsx                   # Router, auth guard & global modal host
        ├── api.js                    # Fetch API client with Bearer token headers
        ├── index.css                 # Tailwind CSS & global theme styles
        ├── main.jsx                  # React root mount
        ├── assets/                   # UI images & brand/icon assets
        │   └── images/               # ai_chatbot_icon.png, pdf_icon.png
        ├── context/                  # Global workspace state & Supabase sync
        │   ├── WorkspaceContext.jsx  # WorkspaceProvider managing auth, PDFs & chats
        │   └── useWorkspace.js       # Context consumer hook
        ├── components/               # Reusable layout, auth & upload UI components
        │   ├── AppLayout.jsx         # Sidebar navigation & responsive shell
        │   ├── AuthModal.jsx         # 3D rotating Register/Login modal with strength meter
        │   ├── ConfirmDeleteModal.jsx# Confirmation dialog for deletions
        │   ├── ConfirmPublicModal.jsx# Safeguard dialog before sharing private PDFs
        │   ├── Icon.jsx              # SVG icon wrapper component
        │   ├── UploadProcessPopup.jsx# Centered indexing queue progress modal
        │   └── UploadScopeModal.jsx  # Private vs. shared PDF access scope selector
        └── pages/                    # Route-level application views
            ├── HomePage.jsx          # Landing & feature overview page
            ├── DashboardPage.jsx     # Workspace summary & quick actions
            ├── PdfUploadPage.jsx     # Drag-and-drop PDF upload page
            ├── ChatPage.jsx          # Split-screen PDF reader & grounded AI chat
            ├── ConversationsPage.jsx # Saved conversation history list
            └── PdfLibraryPage.jsx    # Uploaded PDF cards, scope controls & preview
```

### Folder Responsibilities Summary

- **Backend (`backend/`)**: Separates HTTP routing (`routes/`, `schemas.py`, `server.py`), authentication (`auth/`), PostgreSQL storage (`db/`), Gemini client/prompt orchestration (`llm/`), and the multi-stage PDF RAG workflow (`rag/`).
- **Frontend (`frontend/`)**: Organizes API communication (`src/api.js`), shared state synchronization (`src/context/`), reusable modals/layout (`src/components/`), static/visual assets (`public/`, `src/assets/`), and route pages (`src/pages/`).

---

## Architecture & Workflow Diagrams

### System Architecture

```mermaid
flowchart LR
    Client["React 19 + Vite SPA (frontend/src)"] -->|"/api/* (JSON + Multipart)"| API["FastAPI Server (server.py + routes/)"]
    API -->|"Register / Login / Verify"| Auth["Auth Package (auth/)"]
    API -->|"Users, Chats & PDF Binaries"| DB[("Supabase PostgreSQL (db/)")]
    API -->|"Upload & Q&A"| RAG["LangGraph RAG Package (rag/)"]
    RAG -->|"Text, Tables & Thumbnail"| PyMuPDF["PyMuPDF Extractor (rag/extractor.py)"]
    RAG -->|"Split & Vector Search"| Chroma[("Chroma Store (rag/chunking.py + embedding.py)")]
    RAG -->|"Hybrid BM25 + RRF + Graph"| Generator["Retrieval & LangGraph (rag/retrieval.py + generator.py)"]
    RAG -->|"Embeddings & Generation"| Gemini["Google Gemini Package (llm/)"]
```

### PDF Indexing & Question-Answering Workflow

```mermaid
flowchart TD
    Upload["User Uploads PDF + Chooses Scope (Private or Shared)"] --> Parse["rag/extractor.py Extracts Text, Tables & Page 1 JPEG"]
    Parse --> Split["rag/chunking.py Splits into Chunks (1000 chars, 220 overlap)"]
    Split --> Embed["rag/embedding.py Embeds Chunks (gemini-embedding-001) into Chroma"]
    Embed --> Persist["db/documents.py Saves Metadata, Thumbnail & PDF Bytes to Supabase"]
    Persist --> Ask["User Asks Question in Chat"]
    Ask --> AuthCheck["routes/deps.py + auth/ Verify Token & Session Ownership"]
    AuthCheck --> EnsureLoaded{"Vector Session in Memory?"}
    EnsureLoaded -->|"No (e.g. Server Restart)"| Rehydrate["Re-index Stored PDF Bytes from Supabase"]
    EnsureLoaded -->|"Yes"| Retrieve["rag/retrieval.py Hybrid Vector + BM25 RRF Retrieval"]
    Rehydrate --> Retrieve
    Retrieve -->|"Relevant Chunks Found"| Generate["rag/generator.py + llm/ Generate Grounded Answer + Citations"]
    Retrieve -->|"No Match"| Fallback["rag/generator.py Return Not-Found Fallback"]
```

---

## Setup and Execution Instructions

### Prerequisites

- **Python**: `3.10+`
- **Node.js & npm**: Node.js `18+` (recommended `20+`)
- **Google Gemini API Key**: From Google AI Studio
- **Supabase PostgreSQL Connection String**: From your Supabase project settings (`Database -> Connection string -> URI`)

### 1. Configure Environment Variables

Create `backend/.env` based on `backend/.env.example`:

```powershell
Copy-Item backend\.env.example backend\.env
```

Edit `backend/.env` with your credentials (URL-encode special characters like `@` -> `%40` in passwords if present):

```env
GOOGLE_API_KEY=your_gemini_api_key_here
DATABASE_URL=postgresql://postgres:your_db_password@your_supabase_host:5432/postgres?sslmode=require
```

> Database tables (`users`, `conversations`, `chat_messages`, and `pdf_documents`) are created automatically on first connection via `db.init_db()`.

### 2. Backend Setup & Execution

From the project root (`Project/`):

```powershell
python -m venv backend\venv
backend\venv\Scripts\python.exe -m pip install -r backend\requirements.txt
cd backend
.\venv\Scripts\python.exe -m uvicorn server:app --reload --host 127.0.0.1 --port 8000
```

Verify the backend health check in a browser or terminal:

```text
GET http://127.0.0.1:8000/api/health
```

### 3. Frontend Setup & Execution

In a second terminal from the project root (`Project/`):

```powershell
cd frontend
npm install
npm run dev
```

Open **`http://localhost:5173`** in your browser. Vite automatically proxies all `/api/*` requests to `http://127.0.0.1:8000`.

### 4. Production Build (Optional Single-Server Mode)

To serve the built React app directly from FastAPI on port `8000`:

```powershell
cd frontend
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
| `POST` | `/api/upload` | Extracts text, indexes into Chroma, and saves PDF bytes to Supabase |
| `GET` | `/api/documents/{doc_id}/file` | Streams stored PDF bytes inline for browser viewing |
| `PATCH` | `/api/documents/{doc_id}` | Updates document access scope (`conversation` or `all`) |
| `DELETE` | `/api/documents/{doc_id}` | Deletes PDF from Supabase and Chroma memory |
| `DELETE` | `/api/documents` | Deletes all PDFs owned by the signed-in user |
| `DELETE` | `/api/sessions/{session_id}` | Deletes an indexed PDF session from memory and Supabase |
| `PUT` | `/api/conversations/{conv_id}` | Saves or updates a conversation and its ordered messages |
| `DELETE` | `/api/conversations/{conv_id}` | Deletes a conversation, messages, and private PDFs |
| `POST` | `/api/ask` | Runs LangGraph RAG pipeline across authorized PDF sessions |

---

## Sample Documents, Test Questions & Generated Responses

The examples below illustrate representative PDF contents you can upload to test scoped isolation, exact numeric/factual grounding, page citations, and out-of-scope fallback handling.

### Sample Document 1: `Company_Privacy_Policy.pdf` (Private — Only This Conversation)

**Sample Page Content:**
- **Page 1**: *"Section 1 — Purpose & Scope: This policy governs employee and client document handling across Acme Cloud Systems. Uploaded contracts marked Confidential must remain isolated per project workspace and expire after 90 days unless renewed."*
- **Page 2**: *"Section 3 — Encryption & Access: All files stored at rest use AES-256 encryption, and transport channels require TLS 1.3. Only project administrators and assigned reviewers may export audit logs."*

| Test Question | Generated Response (Plain Text) | Citations |
| :--- | :--- | :--- |
| How long are uploaded confidential contracts retained before expiration? | Uploaded contracts marked Confidential remain isolated per project workspace and expire after 90 days unless renewed (Page 1). | `Company_Privacy_Policy.pdf` (`p.1`) |
| What encryption standards are required for data at rest and in transit? | Files stored at rest use AES-256 encryption, and transport channels require TLS 1.3 (Page 2). | `Company_Privacy_Policy.pdf` (`p.2`) |
| What is the company CEO's personal phone number? | I couldn't find this information in the PDF. | `Company_Privacy_Policy.pdf` (`p.1,2`) |

---

### Sample Document 2: `Q4_Operations_Report.pdf` (Shared — All Conversations)

**Sample Page Content:**
- **Page 1**: *"Executive Overview: Q4 revenue reached \$4.82 million, representing an 18.5% year-over-year increase. Customer retention improved to 94.2% following the October onboarding redesign."*
- **Page 3**: *"Operational Milestones: Support ticket median first-response time dropped from 42 minutes in Q3 to 19 minutes in Q4. The engineering team completed the migration to managed PostgreSQL on November 14, reducing query latency by 31%."*

| Test Question | Generated Response (Plain Text) | Citations |
| :--- | :--- | :--- |
| Summarize the key Q4 financial metrics and operational improvements. | Q4 revenue reached $4.82 million, an 18.5% year-over-year increase, while customer retention improved to 94.2% after the October onboarding redesign (Page 1). Operationally, median first-response time for support tickets improved from 42 minutes in Q3 to 19 minutes in Q4, and the November 14 migration to managed PostgreSQL reduced query latency by 31% (Page 3). | `Q4_Operations_Report.pdf` (`p.1,3`) |
| When was the PostgreSQL migration completed and what was its impact? | The migration to managed PostgreSQL was completed on November 14 and reduced query latency by 31% (Page 3). | `Q4_Operations_Report.pdf` (`p.3`) |
| Who won the annual team hackathon in December? | I couldn't find this information in the PDF. | `Q4_Operations_Report.pdf` (`p.1,3`) |

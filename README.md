# JARVIS OS — Personal AI Memory Operating System

JARVIS OS is a personal AI memory backend designed to combat **Personal Information Entropy** — the fragmentation of bills, medical records, screenshots, notes, PDFs, spreadsheets, and audio files across devices. Upload any personal file and JARVIS automatically extracts text and visual context, structures entities and dates with an LLM, indexes semantic vectors in Qdrant, and answers natural-language queries through hybrid keyword + semantic search.

## Key Features

- **Multi-Format File Ingestion (30+ MIME Types)**: Accepts PDFs, Word documents (`.docx`), Excel/CSV spreadsheets, PowerPoint decks (`.pptx`), screenshots/images, audio/video files, code, notebooks, and plain text.
- **Dual Text & Vision Extraction**: Combines `PyMuPDF`, `python-docx`, `openpyxl`, `python-pptx`, and Tesseract OCR (`pytesseract`) with Groq Vision (`meta-llama/llama-4-scout-17b-16e-instruct`) so photos and screenshots remain searchable even without embedded text.
- **Context Date vs. Upload Date Separation**: Automatically distinguishes `context_date` (when a document's event occurred, e.g., a March bill) from `upload_date` (when it was uploaded).
- **LLM Entity & Metadata Extraction**: Uses Groq (`llama-3.3-70b-versatile`) to classify each memory (`bill`, `medical`, `resume`, `task`, `receipt`, `note`, etc.), summarize it, assign tags and importance, and extract people, monetary amounts, dates, organizations, medicines, deadlines, and contact info into PostgreSQL `JSONB`.
- **Hybrid Search & AI Answers**: Merges PostgreSQL keyword search with Qdrant cosine-similarity semantic search (`all-MiniLM-L6-v2` embeddings, 384 dimensions) and synthesizes direct natural-language answers from retrieved memories.
- **AI Life Clustering**: Dynamically groups active memories into meaningful life clusters via `/memories/clusters`.

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend API** | Python, FastAPI, Uvicorn, Pydantic |
| **Relational Database** | PostgreSQL, SQLAlchemy, Alembic |
| **Vector Database** | Qdrant (`qdrant-client`), `sentence-transformers` (`all-MiniLM-L6-v2`) |
| **LLM & Vision** | Groq API (`llama-3.3-70b-versatile`, `meta-llama/llama-4-scout-17b-16e-instruct`) |
| **Document & OCR Parsing** | PyMuPDF (`fitz`), `pytesseract`, Pillow, `python-docx`, `openpyxl`, `python-pptx`, `pandas` |

## Project Structure

```text
jarvis-personal-ai-with-memory/
├── DEVLOG.md                       # Engineering log & design decisions
├── RESEARCH.md                     # Research notes on MemGPT, RAG, and PIM
├── requirements.txt                # Python dependencies
└── backend/
    ├── main.py                     # FastAPI app entry point, CORS, health & privacy routes
    ├── config.py                   # Environment configuration loader
    ├── alembic.ini                 # Alembic database migration configuration
    ├── alembic/                    # Database migration scripts
    ├── database/
    │   └── connection.py           # SQLAlchemy engine & session dependency
    ├── models/
    │   └── memory.py               # Memory ORM model (UUID, JSONB entities, tags, dates)
    ├── routes/
    │   ├── upload.py               # Multi-format file upload & ingestion pipeline
    │   ├── search.py               # Hybrid keyword + semantic search endpoint
    │   └── memory.py               # CRUD, pagination, stats, archiving, and AI clusters
    ├── services/
    │   ├── extractor.py            # PDF, Office, OCR, and Groq Vision extractors
    │   ├── claude_engine.py        # Groq LLM entity extraction, answering & clustering
    │   ├── embedder.py             # Sentence-Transformers + Qdrant vector operations
    │   ├── searcher.py             # Hybrid PostgreSQL + Qdrant search orchestration
    │   └── ranker.py               # Relevance ranking module (in progress)
    └── test_upload.html            # Built-in browser test UI served at /test
```

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service status and version |
| `GET` | `/health` | Health check |
| `GET` | `/privacy` | Data storage and privacy disclosures |
| `GET` | `/test` | Interactive HTML upload test page |
| `POST` | `/upload/` | Upload a file, extract text/vision/entities, store in PostgreSQL & Qdrant |
| `GET` | `/search/` | Hybrid search (`?q=...&memory_type=...&source_type=...&limit=10`) |
| `GET` | `/memories/` | Paginated list of active memories with optional type/source filters |
| `GET` | `/memories/stats` | Breakdown of active/archived memories by type and source |
| `GET` | `/memories/clusters` | AI-generated thematic clusters of active memories |
| `GET` | `/memories/{memory_id}` | Fetch full details of a single memory |
| `PATCH` | `/memories/{memory_id}` | Update `tags`, `memory_type`, or `summary` |
| `PATCH` | `/memories/{memory_id}/archive` | Archive a memory |

## Local Setup

### 1. Prerequisites

- Python 3.10+
- PostgreSQL running locally
- Qdrant running locally (e.g., via Docker):
  ```bash
  docker run -p 6333:6333 qdrant/qdrant
  ```
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) installed (update `pytesseract.pytesseract.tesseract_cmd` in `backend/services/extractor.py` for your OS).

### 2. Environment Variables

Create a `.env` file in the project root (ensure `.env` is listed in `.gitignore` and never committed):

```env
DATABASE_URL=postgresql://postgres:<password>@localhost:5432/jarvis
GROQ_API_KEY=<your-groq-api-key>
QDRANT_HOST=localhost
QDRANT_PORT=6333
```

### 3. Install Dependencies & Run Migrations

```bash
pip install fastapi uvicorn sqlalchemy psycopg2-binary alembic python-dotenv groq qdrant-client sentence-transformers pymupdf pytesseract pillow python-docx openpyxl python-pptx pandas python-multipart
cd backend
alembic upgrade head
```

### 4. Start the Server

```bash
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Visit `http://localhost:8000/docs` for Swagger API docs or `http://localhost:8000/test` for the built-in upload page.

## Deployment on Railway

This project was previously deployed on **Railway** (Live URL: `[Add your Railway URL here if active]`). To redeploy on Railway:

1. Create a Railway project from this GitHub repository and add a **PostgreSQL** service.
2. Provision **Qdrant** either as a second Railway service using the `qdrant/qdrant` Docker image or via **Qdrant Cloud**.
3. Set the backend service **Root Directory** to `backend` and configure the **Start Command**:
   ```bash
   uvicorn main:app --host 0.0.0.0 --port $PORT
   ```
4. Add a `requirements.txt` with the Python dependencies above. If using Tesseract OCR on Linux/Railway, include `tesseract-ocr` in your Nixpacks/Dockerfile packages and remove the Windows-specific `tesseract_cmd` path in `backend/services/extractor.py`.
5. Set the following **Environment Variables** in Railway:
   - `DATABASE_URL` (`${{Postgres.DATABASE_URL}}`)
   - `GROQ_API_KEY`
   - `QDRANT_HOST` (your Qdrant internal Railway host or Qdrant Cloud URL)
   - `QDRANT_PORT` (`6333`)
6. Run `alembic upgrade head` via a Railway pre-deploy command or one-off shell to initialize the `memories` table.

## Author

**Manchala Krishna Harshith** — B.Tech. Artificial Intelligence & Data Analytics, IIT Madras  
[GitHub](https://github.com/krishnaharshith867) · [LinkedIn](https://linkedin.com/in/krishna-harshith-manchala)

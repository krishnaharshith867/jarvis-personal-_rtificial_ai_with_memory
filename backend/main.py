from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from routes.upload import router as upload_router
from services.embedder import ensure_collection_exists
from pathlib import Path
from routes.search import router as search_router
from routes.memory import router as memory_router

app = FastAPI(
    title="JARVIS OS",
    description="Personal AI Memory Operating System",
    version="0.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Create Qdrant collection when server starts
@app.on_event("startup")
def startup_event():
    ensure_collection_exists()

app.include_router(upload_router)
app.include_router(search_router)
app.include_router(memory_router)

@app.get("/")
def root():
    return {
        "status": "JARVIS is alive",
        "version": "0.1.0"
    }

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.get("/privacy")
def privacy():
    return {
        "data_storage": "All data stored locally on your device only",
        "external_services": [
            "Groq API — text is sent for processing but not stored"
        ],
        "data_sharing": "None — your data is never sold or shared",
        "encryption": "Coming in Phase 2",
        "deletion": "You can delete any memory at any time"
    }

@app.get("/test", response_class=HTMLResponse)
def test_page():
    html_path = Path(__file__).parent / "test_upload.html"
    return html_path.read_text(encoding = "utf-8")
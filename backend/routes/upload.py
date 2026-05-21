import uuid
import shutil
from pathlib import Path
from datetime import datetime
from fastapi import APIRouter, UploadFile, File, HTTPException
from sqlalchemy.orm import Session
from fastapi import Depends
from database.connection import get_db
from models.memory import Memory
from services.extractor import extract_text
from services.claude_engine import extract_entities
from datetime import date
from services.embedder import embed_memory,embed_memory_chunked

router = APIRouter(prefix="/upload", tags=["upload"])

UPLOAD_DIR = Path("storage/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_TYPES = {
    # Documents
    "application/pdf": "pdf",
    "application/msword": "document",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "document",
    "application/vnd.ms-excel": "spreadsheet",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "spreadsheet",
    "application/vnd.ms-powerpoint": "presentation",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": "presentation",
    "text/plain": "text",
    "text/csv": "spreadsheet",
    "application/json": "text",
    "text/markdown": "text",
    "text/html": "text",
    "application/rtf": "document",

    # Images
    "image/png": "screenshot",
    "image/jpeg": "screenshot",
    "image/jpg": "screenshot",
    "image/gif": "image",
    "image/webp": "image",
    "image/bmp": "image",
    "image/tiff": "image",
    "image/heic": "image",
    "image/svg+xml": "image",

    # Audio
    "audio/mpeg": "voice",
    "audio/wav": "voice",
    "audio/ogg": "voice",
    "audio/mp4": "voice",
    "audio/webm": "voice",
    "audio/flac": "voice",

    # Video
    "video/mp4": "video",
    "video/webm": "video",
    "video/quicktime": "video",

    # Code and data
    "application/x-ipynb+json": "notebook",
    "text/x-python": "code",
    "application/javascript": "code",

    # Archives
    "application/zip": "archive",
}

@router.post("/")
async def upload_memory(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    # Step 1 — Validate file type
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"File type {file.content_type} not supported"
        )

    # Step 2 — Generate unique ID and save file to disk
    memory_id = str(uuid.uuid4())
    source_type = ALLOWED_TYPES[file.content_type]
    extension = file.filename.split(".")[-1]
    save_path = UPLOAD_DIR / f"{memory_id}.{extension}"

    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Extract text from file
    extracted, image_description = extract_text(str(save_path), source_type)

    # Extract entities using Groq AI
    entities_data = extract_entities(extracted, image_description)

    # Parse context date
    context_date = None
    if entities_data.get("context_date"):
        try:
            context_date = date.fromisoformat(entities_data["context_date"])
        except:
            context_date = None

    memory = Memory(
    id=memory_id,
    raw_content=extracted,
    extracted_text=extracted,
    image_description=image_description,
    summary=entities_data.get("summary", ""),
    memory_type=entities_data.get("memory_type", "note"),
    source_type=source_type,
    context_date=context_date,
    entities=entities_data.get("entities", {}),
    tags=entities_data.get("auto_tags", []),
    relevance_score=1.0,
    file_path=str(save_path),
    upload_date=datetime.utcnow(),
    source_metadata={
        "original_filename": file.filename,
        "content_type": file.content_type,
        "size_bytes": save_path.stat().st_size,
        "importance": entities_data.get("importance", "medium"),
        "language": entities_data.get("language", "english")
    }
)

    db.add(memory)
    db.commit()
    db.refresh(memory)

    # Choose embedding strategy based on content length
    if len(extracted) > 2000:
    # Large document — chunk it
        point_ids = embed_memory_chunked(
        memory_id=str(memory.id),
        text=extracted,
        metadata={
            "memory_type": entities_data.get("memory_type"),
            "source_type": source_type,
            "summary": entities_data.get("summary"),
            "importance": entities_data.get("importance"),
            "context_date": str(context_date) if context_date else None
        }
    )
        point_id = point_ids[0] if point_ids else ""
    else:
        # Small document — single embedding
        embed_text = f"{entities_data.get('summary', '')} {' '.join(entities_data.get('auto_tags', []))} {extracted}"
        point_id = embed_memory(
        memory_id=str(memory.id),
        text=embed_text,
        metadata={
            "memory_type": entities_data.get("memory_type"),
            "source_type": source_type,
            "summary": entities_data.get("summary"),
            "importance": entities_data.get("importance"),
            "context_date": str(context_date) if context_date else None
        }
    )

    # Save Qdrant point ID back to PostgreSQL
    memory.embedding_id = point_id
    db.commit()
    # Step 5 — Return response
    return {
    "memory_id": str(memory.id),
    "filename": file.filename,
    "source_type": source_type,
    "memory_type": entities_data.get("memory_type"),
    "summary": entities_data.get("summary"),
    "entities": entities_data.get("entities"),
    "tags": entities_data.get("auto_tags"),
    "importance": entities_data.get("importance"),
    "context_date": str(context_date) if context_date else None,
    "image_description": image_description[:200] if image_description else None,
    "status": "uploaded, extracted and understood",
    "preview": extracted[:200] if extracted else image_description[:200]
}
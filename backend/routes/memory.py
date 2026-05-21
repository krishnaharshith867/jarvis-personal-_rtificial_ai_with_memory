from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import func
from typing import Optional
from pydantic import BaseModel
from database.connection import get_db
from models.memory import Memory
from services.embedder import delete_embedding

router = APIRouter(prefix="/memories", tags=["memories"])


# ─────────────────────────────────────────
# REQUEST MODELS
# ─────────────────────────────────────────

class MemoryUpdate(BaseModel):
    tags: Optional[list] = None
    memory_type: Optional[str] = None
    summary: Optional[str] = None
    notes: Optional[str] = None


# ─────────────────────────────────────────
# LIST ALL MEMORIES
# ─────────────────────────────────────────

@router.get("/")
def list_memories(
    page: int = 1,
    limit: int = 20,
    memory_type: Optional[str] = None,
    source_type: Optional[str] = None,
    importance: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """
    Returns paginated list of all memories.
    Supports filtering by type, source, importance.
    """
    offset = (page - 1) * limit

    q = db.query(Memory).filter(Memory.is_archived == False)

    if memory_type:
        q = q.filter(Memory.memory_type == memory_type)
    if source_type:
        q = q.filter(Memory.source_type == source_type)
    if importance:
        q = q.filter(
            Memory.source_metadata["importance"].astext == importance
        )

    total = q.count()
    memories = q.order_by(
        Memory.relevance_score.desc(),
        Memory.upload_date.desc()
    ).offset(offset).limit(limit).all()

    return {
        "total": total,
        "page": page,
        "limit": limit,
        "total_pages": (total + limit - 1) // limit,
        "memories": [format_memory(m) for m in memories]
    }


# ─────────────────────────────────────────
# GET SINGLE MEMORY
# ─────────────────────────────────────────

@router.get("/stats")
def get_stats(db: Session = Depends(get_db)):
    """
    Returns counts and statistics about stored memories.
    Used by the dashboard.
    """
    total = db.query(Memory).filter(
        Memory.is_archived == False
    ).count()

    # Count by memory type
    by_type = db.query(
        Memory.memory_type,
        func.count(Memory.id).label("count")
    ).filter(
        Memory.is_archived == False
    ).group_by(Memory.memory_type).all()

    # Count by source type
    by_source = db.query(
        Memory.source_type,
        func.count(Memory.id).label("count")
    ).filter(
        Memory.is_archived == False
    ).group_by(Memory.source_type).all()

    return {
        "total_memories": total,
        "by_type": {row.memory_type: row.count for row in by_type},
        "by_source": {row.source_type: row.count for row in by_source},
    }


# ─────────────────────────────────────────
# MEMORY CLUSTERS
# ─────────────────────────────────────────

@router.get("/clusters")
def get_clusters(db: Session = Depends(get_db)):
    """
    Groups memories into life clusters.
    Finance, Health, Career, People, Personal.
    """
    clusters = {
        "Finance": ["bill", "receipt", "spreadsheet"],
        "Health": ["medical"],
        "Career": ["resume", "document", "presentation", "code", "notebook"],
        "Personal": ["note", "voice_note", "image"],
        "Tasks": ["task"],
        "Contacts": ["contact"]
    }

    result = {}

    for cluster_name, types in clusters.items():
        memories = db.query(Memory).filter(
            Memory.memory_type.in_(types),
            Memory.is_archived == False
        ).order_by(
            Memory.upload_date.desc()
        ).limit(5).all()

        count = db.query(Memory).filter(
            Memory.memory_type.in_(types),
            Memory.is_archived == False
        ).count()

        result[cluster_name] = {
            "count": count,
            "types": types,
            "recent": [format_memory(m) for m in memories]
        }

    return result


# ─────────────────────────────────────────
# GET ONE MEMORY
# ─────────────────────────────────────────

@router.get("/{memory_id}")
def get_memory(memory_id: str, db: Session = Depends(get_db)):
    """
    Returns full detail of a single memory.
    """
    memory = db.query(Memory).filter(
        Memory.id == memory_id
    ).first()

    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found")

    return {
        **format_memory(memory),
        "extracted_text": memory.extracted_text,
        "image_description": memory.image_description,
        "raw_content": memory.raw_content,
        "embedding_id": memory.embedding_id,
        "connections": memory.connections,
        "source_metadata": memory.source_metadata
    }


# ─────────────────────────────────────────
# UPDATE MEMORY
# ─────────────────────────────────────────

@router.patch("/{memory_id}")
def update_memory(
    memory_id: str,
    update: MemoryUpdate,
    db: Session = Depends(get_db)
):
    """
    Update tags, type, or summary of a memory.
    Useful for correcting wrong extractions.
    """
    memory = db.query(Memory).filter(
        Memory.id == memory_id
    ).first()

    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found")

    if update.tags is not None:
        memory.tags = update.tags
    if update.memory_type is not None:
        memory.memory_type = update.memory_type
    if update.summary is not None:
        memory.summary = update.summary

    db.commit()
    db.refresh(memory)

    return {
        "status": "updated",
        "memory_id": memory_id,
        "memory": format_memory(memory)
    }


# ─────────────────────────────────────────
# DELETE MEMORY
# ─────────────────────────────────────────

@router.delete("/{memory_id}")
def delete_memory(memory_id: str, db: Session = Depends(get_db)):
    """
    Deletes a memory from PostgreSQL and Qdrant.
    Also deletes the file from disk.
    """
    memory = db.query(Memory).filter(
        Memory.id == memory_id
    ).first()

    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found")

    # Delete vector from Qdrant
    if memory.embedding_id:
        delete_embedding(memory.embedding_id)

    # Delete file from disk
    if memory.file_path:
        from pathlib import Path
        file = Path(memory.file_path)
        if file.exists():
            file.unlink()

    # Delete from PostgreSQL
    db.delete(memory)
    db.commit()

    return {
        "status": "deleted",
        "memory_id": memory_id
    }


# ─────────────────────────────────────────
# ARCHIVE MEMORY
# ─────────────────────────────────────────

@router.patch("/{memory_id}/archive")
def archive_memory(memory_id: str, db: Session = Depends(get_db)):
    """
    Archives a memory instead of deleting it.
    Archived memories don't appear in search.
    But can be retrieved if specifically requested.
    """
    memory = db.query(Memory).filter(
        Memory.id == memory_id
    ).first()

    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found")

    memory.is_archived = True
    db.commit()

    return {
        "status": "archived",
        "memory_id": memory_id
    }


# ─────────────────────────────────────────
# HELPER
# ─────────────────────────────────────────

def format_memory(memory: Memory) -> dict:
    """
    Converts a Memory object to a clean dictionary.
    Used by all endpoints.
    """
    return {
        "memory_id": str(memory.id),
        "memory_type": memory.memory_type,
        "source_type": memory.source_type,
        "summary": memory.summary,
        "context_date": str(memory.context_date) if memory.context_date else None,
        "upload_date": str(memory.upload_date),
        "tags": memory.tags or [],
        "entities": memory.entities or {},
        "relevance_score": memory.relevance_score,
        "is_archived": memory.is_archived,
        "file_path": memory.file_path
    }
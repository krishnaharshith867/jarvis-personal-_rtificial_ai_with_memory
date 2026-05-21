from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import func
from typing import Optional
from pydantic import BaseModel
from database.connection import get_db
from models.memory import Memory
from services.embedder import delete_embedding
from services.claude_engine import generate_ai_clusters

router = APIRouter(prefix="/memories", tags=["memories"])


# ─────────────────────────────────────────
# REQUEST MODELS
# ─────────────────────────────────────────

class MemoryUpdate(BaseModel):
    tags: Optional[list] = None
    memory_type: Optional[str] = None
    summary: Optional[str] = None


# ─────────────────────────────────────────
# LIST ALL MEMORIES
# ─────────────────────────────────────────

@router.get("/")
def list_memories(
    page: int = 1,
    limit: int = 20,
    memory_type: Optional[str] = None,
    source_type: Optional[str] = None,
    db: Session = Depends(get_db)
):
    offset = (page - 1) * limit
    q = db.query(Memory).filter(Memory.is_archived == False)

    if memory_type:
        q = q.filter(Memory.memory_type == memory_type)
    if source_type:
        q = q.filter(Memory.source_type == source_type)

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
# STATS
# ─────────────────────────────────────────

@router.get("/stats")
def get_stats(db: Session = Depends(get_db)):
    total = db.query(Memory).filter(
        Memory.is_archived == False
    ).count()

    archived = db.query(Memory).filter(
        Memory.is_archived == True
    ).count()

    by_type = db.query(
        Memory.memory_type,
        func.count(Memory.id).label("count")
    ).filter(
        Memory.is_archived == False
    ).group_by(Memory.memory_type).all()

    by_source = db.query(
        Memory.source_type,
        func.count(Memory.id).label("count")
    ).filter(
        Memory.is_archived == False
    ).group_by(Memory.source_type).all()

    return {
        "total_memories": total,
        "archived_memories": archived,
        "by_type": {row.memory_type: row.count for row in by_type},
        "by_source": {row.source_type: row.count for row in by_source}
    }


# ─────────────────────────────────────────
# AI CLUSTERS
# ─────────────────────────────────────────

@router.get("/clusters")
def get_clusters(db: Session = Depends(get_db)):
    """
    Uses Groq AI to intelligently group memories
    into meaningful life clusters based on content.
    """
    memories = db.query(Memory).filter(
        Memory.is_archived == False
    ).order_by(Memory.upload_date.desc()).all()

    if not memories:
        return {}

    # Build memory data for Groq
    memory_data = []
    memory_map = {}

    for m in memories:
        data = {
            "id": str(m.id),
            "memory_type": m.memory_type or "note",
            "summary": m.summary or "",
            "tags": m.tags or [],
            "context_date": str(m.context_date) if m.context_date else None,
            "entities": m.entities or {}
        }
        memory_data.append(data)
        memory_map[str(m.id)] = format_memory(m)

    # Ask Groq to cluster
    ai_clusters = generate_ai_clusters(memory_data)

    # Attach full memory details to each cluster
    result = {}
    for cluster_name, cluster_data in ai_clusters.items():
        memory_ids = cluster_data.get("memory_ids", [])
        full_memories = [
            memory_map[mid]
            for mid in memory_ids
            if mid in memory_map
        ]
        result[cluster_name] = {
            "description": cluster_data.get("description", ""),
            "count": len(full_memories),
            "memories": full_memories
        }

    return result


# ─────────────────────────────────────────
# GET SINGLE MEMORY
# ─────────────────────────────────────────

@router.get("/stats/summary")
def get_summary(db: Session = Depends(get_db)):
    total = db.query(Memory).filter(
        Memory.is_archived == False
    ).count()
    return {"total": total}


@router.get("/{memory_id}")
def get_memory(memory_id: str, db: Session = Depends(get_db)):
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
# ARCHIVE MEMORY
# ─────────────────────────────────────────

@router.patch("/{memory_id}/archive")
def archive_memory(memory_id: str, db: Session = Depends(get_db)):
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
# RESTORE MEMORY
# ─────────────────────────────────────────

@router.patch("/{memory_id}/restore")
def restore_memory(memory_id: str, db: Session = Depends(get_db)):
    memory = db.query(Memory).filter(
        Memory.id == memory_id
    ).first()

    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found")

    if not memory.is_archived:
        raise HTTPException(status_code=400, detail="Memory is not archived")

    memory.is_archived = False
    db.commit()

    return {
        "status": "restored",
        "memory_id": memory_id
    }


# ─────────────────────────────────────────
# DELETE MEMORY
# ─────────────────────────────────────────

@router.delete("/{memory_id}")
def delete_memory(memory_id: str, db: Session = Depends(get_db)):
    memory = db.query(Memory).filter(
        Memory.id == memory_id
    ).first()

    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found")

    if memory.embedding_id:
        delete_embedding(memory.embedding_id)

    if memory.file_path:
        from pathlib import Path
        file = Path(memory.file_path)
        if file.exists():
            file.unlink()

    db.delete(memory)
    db.commit()

    return {
        "status": "deleted",
        "memory_id": memory_id
    }


# ─────────────────────────────────────────
# RECYCLE BIN
# ─────────────────────────────────────────

@router.get("/bin/all")
def get_recycle_bin(db: Session = Depends(get_db)):
    memories = db.query(Memory).filter(
        Memory.is_archived == True
    ).order_by(Memory.upload_date.desc()).all()

    return {
        "total": len(memories),
        "memories": [format_memory(m) for m in memories]
    }


@router.delete("/bin/empty")
def empty_recycle_bin(db: Session = Depends(get_db)):
    archived = db.query(Memory).filter(
        Memory.is_archived == True
    ).all()

    count = len(archived)

    for memory in archived:
        if memory.embedding_id:
            delete_embedding(memory.embedding_id)

        if memory.file_path:
            from pathlib import Path
            file = Path(memory.file_path)
            if file.exists():
                file.unlink()

        db.delete(memory)

    db.commit()

    return {
        "status": "bin emptied",
        "deleted_count": count
    }


@router.delete("/bin/{memory_id}")
def delete_from_bin(memory_id: str, db: Session = Depends(get_db)):
    memory = db.query(Memory).filter(
        Memory.id == memory_id,
        Memory.is_archived == True
    ).first()

    if not memory:
        raise HTTPException(
            status_code=404,
            detail="Memory not found in recycle bin"
        )

    if memory.embedding_id:
        delete_embedding(memory.embedding_id)

    if memory.file_path:
        from pathlib import Path
        file = Path(memory.file_path)
        if file.exists():
            file.unlink()

    db.delete(memory)
    db.commit()

    return {
        "status": "permanently deleted",
        "memory_id": memory_id
    }


# ─────────────────────────────────────────
# HELPER
# ─────────────────────────────────────────

def format_memory(memory: Memory) -> dict:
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
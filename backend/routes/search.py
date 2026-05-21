from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from database.connection import get_db
from services.searcher import hybrid_search

router = APIRouter(prefix="/search", tags=["search"])

@router.get("/")
def search_memories(
    q: str = Query(..., description="Search query"),
    memory_type: str = Query(None, description="Filter by type: bill, medical, resume, task, note"),
    source_type: str = Query(None, description="Filter by source: pdf, screenshot, voice, text"),
    limit: int = Query(10, description="Number of results to return"),
    db: Session = Depends(get_db)
):
    """
    Main search endpoint for JARVIS.
    Combines keyword and semantic search.
    Returns results and an AI-generated answer.
    """
    results = hybrid_search(
        db=db,
        query=q,
        memory_type=memory_type,
        source_type=source_type,
        limit=limit
    )
    return results
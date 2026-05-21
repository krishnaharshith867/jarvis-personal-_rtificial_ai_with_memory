from sqlalchemy.orm import Session
from sqlalchemy import or_, and_, cast, String
from models.memory import Memory
from services.embedder import search_similar
from services.claude_engine import generate_answer
from datetime import datetime


def keyword_search(db: Session, query: str, 
                   memory_type: str = None,
                   source_type: str = None,
                   limit: int = 10) -> list:
    """
    Searches PostgreSQL using keyword matching.
    Fast but exact — only finds what you literally typed.
    """
    # Base query
    q = db.query(Memory).filter(Memory.is_archived == False)

    # Filter by memory type if provided
    if memory_type:
        q = q.filter(Memory.memory_type == memory_type)

    # Filter by source type if provided
    if source_type:
        q = q.filter(Memory.source_type == source_type)

    # Search in extracted_text, summary, tags, image_description
    search_filter = or_(
        Memory.extracted_text.ilike(f"%{query}%"),
        Memory.summary.ilike(f"%{query}%"),
        Memory.image_description.ilike(f"%{query}%"),
        cast(Memory.tags, String).ilike(f"%{query}%")
    )

    q = q.filter(search_filter)

    # Order by relevance score then upload date
    q = q.order_by(
        Memory.relevance_score.desc(),
        Memory.upload_date.desc()
    )

    return q.limit(limit).all()


def semantic_search(db: Session, query: str, 
                    top_k: int = 10) -> list:
    """
    Searches Qdrant using vector similarity.
    Finds memories by meaning, not exact words.
    """
    # Get similar vectors from Qdrant
    qdrant_results = search_similar(query, top_k=top_k)

    if not qdrant_results:
        return []

    # Get memory IDs from Qdrant results
    memory_ids = [r["memory_id"] for r in qdrant_results]
    scores = {r["memory_id"]: r["score"] for r in qdrant_results}

    # Fetch full memory records from PostgreSQL
    memories = db.query(Memory).filter(
        Memory.id.in_(memory_ids),
        Memory.is_archived == False
    ).all()

    # Attach similarity scores to memories
    for memory in memories:
        memory._semantic_score = scores.get(str(memory.id), 0)

    # Sort by semantic score
    memories.sort(key=lambda m: m._semantic_score, reverse=True)

    return memories


def hybrid_search(db: Session, query: str,
                  memory_type: str = None,
                  source_type: str = None,
                  limit: int = 10) -> dict:
    """
    Combines keyword and semantic search.
    This is the main search function of JARVIS.

    Returns both results and an AI-generated answer.
    """
    # Run both searches
    keyword_results = keyword_search(
        db, query, memory_type, source_type, limit
    )
    semantic_results = semantic_search(db, query, top_k=limit)

    # Combine and deduplicate results
    seen_ids = set()
    combined = []

    # Add semantic results first (meaning-based, higher quality)
    for memory in semantic_results:
        if str(memory.id) not in seen_ids:
            seen_ids.add(str(memory.id))
            combined.append({
                "memory": memory,
                "match_type": "semantic",
                "score": getattr(memory, '_semantic_score', 0)
            })

    # Add keyword results that semantic missed
    for memory in keyword_results:
        if str(memory.id) not in seen_ids:
            seen_ids.add(str(memory.id))
            combined.append({
                "memory": memory,
                "match_type": "keyword",
                "score": memory.relevance_score
            })

    # Format results
    formatted = []
    for item in combined[:limit]:
        memory = item["memory"]
        formatted.append({
            "memory_id": str(memory.id),
            "memory_type": memory.memory_type,
            "source_type": memory.source_type,
            "summary": memory.summary,
            "context_date": str(memory.context_date) if memory.context_date else None,
            "upload_date": str(memory.upload_date),
            "tags": memory.tags,
            "entities": memory.entities,
            "image_description": memory.image_description,
            "preview": (memory.extracted_text or memory.image_description or "")[:300],
            "match_type": item["match_type"],
            "score": round(item["score"], 3)
        })

    # Generate AI answer using top results
    answer = ""
    if formatted:
        top_memories = [
            {
                "memory_type": r["memory_type"],
                "context_date": r["context_date"],
                "summary": r["summary"],
                "extracted_text": r["preview"]
            }
            for r in formatted[:3]
        ]
        answer = generate_answer(query, top_memories)

    return {
        "query": query,
        "total_results": len(formatted),
        "answer": answer,
        "results": formatted
    }
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from sentence_transformers import SentenceTransformer
from config import QDRANT_HOST, QDRANT_PORT
import uuid

# Load the embedding model once when server starts
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to Qdrant
client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

COLLECTION_NAME = "jarvis_memories"


def ensure_collection_exists():
    """
    Creates the Qdrant collection if it doesn't exist.
    Called once when server starts.
    """
    collections = client.get_collections().collections
    names = [c.name for c in collections]

    if COLLECTION_NAME not in names:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=384,
                distance=Distance.COSINE
            )
        )
        print(f"Created Qdrant collection: {COLLECTION_NAME}")
    else:
        print(f"Qdrant collection already exists: {COLLECTION_NAME}")


def embed_memory(memory_id: str, text: str, metadata: dict) -> str:
    """
    Converts text to vector and stores it in Qdrant.
    Returns the point ID used in Qdrant.
    """
    # Generate vector from text
    vector = model.encode(text).tolist()

    # Generate unique point ID
    point_id = str(uuid.uuid4())

    # Store in Qdrant
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "memory_id": memory_id,
                    **metadata
                }
            )
        ]
    )

    return point_id


def search_similar(query: str, top_k: int = 5) -> list:
    """
    Takes a natural language query.
    Returns top_k most semantically similar memories.
    """
    # Convert query to vector
    query_vector = model.encode(query).tolist()

    try:
        # Qdrant 1.18.0 API
        results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=top_k
        ).points

        return [
            {
                "memory_id": hit.payload.get("memory_id"),
                "score": hit.score,
                "metadata": hit.payload
            }
            for hit in results
        ]

    except Exception as e:
        print(f"Qdrant search error: {str(e)}")
        return []


def delete_embedding(point_id: str):
    """
    Removes a vector from Qdrant.
    Called when a memory is deleted.
    """
    try:
        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=[point_id]
        )
    except Exception as e:
        print(f"Qdrant delete error: {str(e)}")

def embed_memory_chunked(memory_id: str, text: str, 
                          metadata: dict, chunk_size: int = 500) -> list:
    """
    For large documents, splits text into chunks.
    Each chunk gets its own vector in Qdrant.
    Returns list of point IDs.
    """
    # Split text into chunks with overlap
    words = text.split()
    chunks = []
    overlap = 50  # words overlap between chunks for context continuity

    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)

    if not chunks:
        return []

    point_ids = []

    for i, chunk in enumerate(chunks):
        vector = model.encode(chunk).tolist()
        point_id = str(uuid.uuid4())

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "memory_id": memory_id,
                        "chunk_index": i,
                        "total_chunks": len(chunks),
                        "chunk_text": chunk[:200],
                        **metadata
                    }
                )
            ]
        )
        point_ids.append(point_id)

    print(f"Embedded {len(chunks)} chunks for memory {memory_id[:8]}")
    return point_ids
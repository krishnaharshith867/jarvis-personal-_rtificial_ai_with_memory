from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from sentence_transformers import SentenceTransformer
from config import QDRANT_HOST, QDRANT_PORT
import uuid

# Load the embedding model once when server starts
# This runs locally on your computer — no API needed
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
                size=384,        # all-MiniLM-L6-v2 produces 384-dimensional vectors
                distance=Distance.COSINE  # measures similarity between vectors
            )
        )
        print(f"Created Qdrant collection: {COLLECTION_NAME}")
    else:
        print(f"Qdrant collection already exists: {COLLECTION_NAME}")


def embed_memory(memory_id: str, text: str, metadata: dict) -> str:
    """
    Converts text to vector and stores it in Qdrant.
    Returns the point ID used in Qdrant.

    memory_id  → the PostgreSQL UUID of this memory
    text       → the text to embed (extracted_text + summary + tags)
    metadata   → extra info stored alongside the vector
    """
    # Generate vector from text
    vector = model.encode(text).tolist()

    # Use memory_id as the Qdrant point ID
    # This makes it easy to link back to PostgreSQL
    point_id = str(uuid.uuid4())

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

    # Search Qdrant for similar vectors
    results = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_vector,
        limit=top_k
    )

    return [
        {
            "memory_id": hit.payload.get("memory_id"),
            "score": hit.score,
            "metadata": hit.payload
        }
        for hit in results
    ]


def delete_embedding(point_id: str):
    """
    Removes a vector from Qdrant.
    Called when a memory is deleted.
    """
    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=[point_id]
    )
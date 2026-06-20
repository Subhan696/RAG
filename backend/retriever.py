"""
Retriever: given a user's question, find the most relevant chunks in AstraDB.

How it works:
  1. Embed the question into a 768-number vector (same "meaning space" as the
     stored chunks, but tagged as a QUERY).
  2. Ask AstraDB for the chunks whose vectors point most similarly — i.e. the
     passages closest in meaning to the question.

This is the "Retrieval" in Retrieval-Augmented Generation.
"""

from typing import List, Dict

from ingestion.store import get_collection
from ingestion.embedder import embed_query
from ingestion.config import RETRIEVE_K


def retrieve(query: str, k: int = RETRIEVE_K) -> List[Dict]:
    """Return up to k chunks most similar to `query`, best first."""
    collection = get_collection()
    query_vector = embed_query(query)

    results = collection.find(
        {},                              # no metadata filter — search everything
        sort={"$vector": query_vector},  # order by closeness to the question
        limit=k,
        include_similarity=True,         # attach a 0..1 closeness score
        projection={"$vector": False},   # we don't need the raw numbers back
    )

    chunks: List[Dict] = []
    for doc in results:
        chunks.append({
            "text": doc.get("text", ""),
            "source": doc.get("source", "unknown"),
            "location": doc.get("location", ""),
            "source_type": doc.get("source_type", ""),
            "similarity": doc.get("$similarity"),
        })
    return chunks

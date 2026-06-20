"""
Store: save chunks (text + vector + metadata) into the AstraDB collection.

Think of the collection as one big table where each row is a chunk. The special
"$vector" field is the chunk's embedding — AstraDB indexes it so we can later
ask "find the rows whose vectors are closest to this question's vector".
"""

from typing import List, Dict

from astrapy import DataAPIClient

from .config import (
    ASTRA_DB_API_ENDPOINT,
    ASTRA_DB_APPLICATION_TOKEN,
    ASTRA_DB_KEYSPACE,
    ASTRA_DB_COLLECTION,
    EMBEDDING_DIM,
    require_astra,
)


def get_collection():
    """Connect and return the collection, creating it on first use."""
    require_astra()
    client = DataAPIClient(ASTRA_DB_APPLICATION_TOKEN)
    db = client.get_database(ASTRA_DB_API_ENDPOINT, keyspace=ASTRA_DB_KEYSPACE)
    if ASTRA_DB_COLLECTION in db.list_collection_names():
        return db.get_collection(ASTRA_DB_COLLECTION)
    # First time: create it sized for our embeddings, using cosine similarity.
    return db.create_collection(ASTRA_DB_COLLECTION, dimension=EMBEDDING_DIM, metric="cosine")


def store_chunks(source: str, chunks: List[Dict], embeddings: List[List[float]]) -> int:
    """
    Replace any existing chunks for `source`, then insert the new ones.
    Re-ingesting the same file updates it cleanly instead of duplicating.
    Returns the number of chunks stored.
    """
    collection = get_collection()

    # Remove old chunks from this same source (idempotent re-ingest).
    collection.delete_many({"source": source})

    docs = []
    for chunk, vector in zip(chunks, embeddings):
        meta = chunk["metadata"]
        docs.append({
            "_id": f"{source}::{meta['chunk_index']}",  # stable id => no dupes
            "$vector": vector,
            "text": chunk["text"],
            **meta,  # source, source_type, page/section, chunk_index, location
        })

    if docs:
        collection.insert_many(docs)
    return len(docs)

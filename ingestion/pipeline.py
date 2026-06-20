"""
One reusable function that runs the whole ingestion pipeline for a single
source, so both the CLI (ingest.py) and the web API (backend/api.py) share the
exact same logic: load -> chunk -> embed -> store.
"""

from typing import Dict

from .loaders import load_source
from .chunker import chunk_units
from .embedder import embed_texts
from .store import store_chunks


def ingest_source(path_or_url: str) -> Dict:
    """Ingest one file path or URL. Returns a small summary dict."""
    units = load_source(path_or_url)
    if not units:
        raise ValueError("No text could be extracted from that source.")

    chunks = chunk_units(units)
    vectors = embed_texts([c["text"] for c in chunks])

    source = units[0]["metadata"]["source"]
    stored = store_chunks(source, chunks, vectors)
    return {"source": source, "units": len(units), "chunks": stored}

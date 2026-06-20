"""
Ingest CLI — the Phase 2 entry point. Ties the pipeline together:

    load  ->  chunk  ->  embed  ->  store

Usage (run from the project root, using the venv's Python):

    # See how a document gets chunked, WITHOUT embedding or storing
    # (no Gemini key needed) — great for understanding chunking:
    .venv\\Scripts\\python.exe -m ingestion.ingest sample_docs\\handbook.txt --dry-run

    # Full ingest: embed the chunks and store them in AstraDB
    # (needs GOOGLE_API_KEY in .env):
    .venv\\Scripts\\python.exe -m ingestion.ingest sample_docs\\handbook.txt
    .venv\\Scripts\\python.exe -m ingestion.ingest path\\to\\file.pdf
    .venv\\Scripts\\python.exe -m ingestion.ingest https://example.com/some-page
"""

import argparse

from .loaders import load_source
from .chunker import chunk_units, count_tokens


def _source_name(path_or_url: str, units) -> str:
    """The label we store as 'source' (filename or URL)."""
    return units[0]["metadata"]["source"] if units else path_or_url


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a document into the RAG knowledge base.")
    parser.add_argument("source", help="Path to a .pdf/.docx/.txt file, or an http(s) URL")
    parser.add_argument("--dry-run", action="store_true",
                        help="Parse and chunk only; print a preview. No embedding/storing.")
    args = parser.parse_args()

    # 1) LOAD: raw source -> document units (with page/section metadata)
    print(f"Loading: {args.source}")
    units = load_source(args.source)
    if not units:
        raise SystemExit("No text could be extracted from that source.")
    print(f"  -> {len(units)} unit(s) extracted (pages/sections).")

    # 2) CHUNK: units -> evenly-sized, overlapping chunks
    chunks = chunk_units(units)
    token_counts = [count_tokens(c["text"]) for c in chunks]
    avg = sum(token_counts) / len(token_counts)
    print(f"  -> {len(chunks)} chunk(s). Tokens per chunk: "
          f"min={min(token_counts)}, avg={avg:.0f}, max={max(token_counts)}")

    # Show a few chunks so you can SEE what gets stored.
    preview_n = min(3, len(chunks))
    print(f"\n--- Preview of first {preview_n} chunk(s) ---")
    for c in chunks[:preview_n]:
        meta = c["metadata"]
        loc = meta.get("location") or "(no location)"
        snippet = c["text"][:220].replace("\n", " ")
        print(f"\n[chunk {meta['chunk_index']}] source='{meta['source']}'  {loc}")
        print(f"  {snippet}{'...' if len(c['text']) > 220 else ''}")

    if args.dry_run:
        print("\n[dry-run] Done. Nothing was embedded or stored.")
        return

    # 3) EMBED: chunk text -> 768-number vectors (needs Gemini key)
    from .embedder import embed_texts   # imported here so --dry-run needs no key
    from .store import store_chunks

    from .config import EMBEDDING_MODEL
    print(f"\nEmbedding {len(chunks)} chunk(s) with {EMBEDDING_MODEL} ...")
    vectors = embed_texts([c["text"] for c in chunks])
    print(f"  -> got {len(vectors)} vectors, each {len(vectors[0])} numbers long.")

    # 4) STORE: write to AstraDB
    source = _source_name(args.source, units)
    print(f"Storing into AstraDB collection (source='{source}') ...")
    n = store_chunks(source, chunks, vectors)
    print(f"\n[OK] Stored {n} chunk(s). Inspect them with:")
    print("     .venv\\Scripts\\python.exe -m ingestion.peek")


if __name__ == "__main__":
    main()

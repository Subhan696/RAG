"""
Phase 1 — AstraDB connection test.

Run this to prove your machine can connect to AstraDB and do everything
the RAG agent will later need: create a collection, store a vector,
search by vector similarity, and delete the test data afterwards.

    python backend/test_connection.py

If it prints "ALL CHECKS PASSED", your plumbing works and we can move on.
"""

import os
import sys

from dotenv import load_dotenv
from astrapy import DataAPIClient

# A tiny "fake embedding" so we don't need the Gemini API yet.
# Real embeddings come in Phase 3. text-embedding-004 produces 768 numbers
# per chunk; we mimic that dimension here so the collection is set up right.
VECTOR_DIM = 768
TEST_COLLECTION = "phase1_connection_test"


def fail(msg: str) -> None:
    """Print a friendly error and stop."""
    print(f"\n[X] {msg}")
    sys.exit(1)


def main() -> None:
    # 1) Load the secrets from .env into environment variables.
    load_dotenv()
    endpoint = os.getenv("ASTRA_DB_API_ENDPOINT", "").strip()
    token = os.getenv("ASTRA_DB_APPLICATION_TOKEN", "").strip()
    keyspace = os.getenv("ASTRA_DB_KEYSPACE", "default_keyspace").strip()

    print("Phase 1 - AstraDB connection test")
    print("=" * 40)

    # 2) Make sure the user actually filled in the .env file.
    if not endpoint or not token:
        fail(
            "Missing credentials. Open the .env file and fill in:\n"
            "    ASTRA_DB_API_ENDPOINT=https://<db-id>-<region>.apps.astra.datastax.com\n"
            "    ASTRA_DB_APPLICATION_TOKEN=AstraCS:...\n"
            "See the README for where to find these."
        )
    print(f"[1/6] Read credentials from .env  (endpoint host: {endpoint.split('//')[-1][:30]}...)")

    # 3) Connect to the database.
    try:
        client = DataAPIClient(token)
        db = client.get_database(endpoint, keyspace=keyspace)
        existing = db.list_collection_names()
    except Exception as e:
        fail(f"Could not connect to AstraDB. Check endpoint/token/keyspace.\n    Details: {e}")
    print(f"[2/6] Connected. Keyspace '{keyspace}' currently has {len(existing)} collection(s).")

    # 4) Create a temporary test collection set up for 768-dim cosine search.
    try:
        if TEST_COLLECTION in existing:
            db.drop_collection(TEST_COLLECTION)  # clean leftover from a previous run
        collection = db.create_collection(
            TEST_COLLECTION,
            dimension=VECTOR_DIM,
            metric="cosine",  # how "closeness" between vectors is measured
        )
    except Exception as e:
        fail(f"Connected, but could not create a collection (token may lack write permission).\n    Details: {e}")
    print(f"[3/6] Created test collection '{TEST_COLLECTION}' (dim={VECTOR_DIM}, metric=cosine).")

    # 5) Insert two fake documents, each with a vector.
    #    Vector A points one way, Vector B points another, so a search
    #    aimed at A's direction should return A first.
    vec_a = [1.0] + [0.0] * (VECTOR_DIM - 1)   # [1, 0, 0, ...]
    vec_b = [0.0, 1.0] + [0.0] * (VECTOR_DIM - 2)  # [0, 1, 0, ...]
    try:
        collection.insert_many([
            {"_id": "doc_a", "text": "I am document A", "$vector": vec_a},
            {"_id": "doc_b", "text": "I am document B", "$vector": vec_b},
        ])
    except Exception as e:
        fail(f"Could not insert documents.\n    Details: {e}")
    print("[4/6] Inserted 2 test documents with vectors.")

    # 6) Vector search: ask "what's closest to A's direction?" -> expect doc_a.
    try:
        results = list(collection.find(
            {},
            sort={"$vector": vec_a},
            limit=1,
            include_similarity=True,
        ))
    except Exception as e:
        fail(f"Could not run vector search.\n    Details: {e}")

    if not results or results[0]["_id"] != "doc_a":
        fail(f"Vector search returned the wrong result: {results}")
    score = results[0].get("$similarity")
    print(f"[5/6] Vector search works. Closest match: '{results[0]['text']}' (similarity={score:.3f}).")

    # 7) Clean up so we don't leave test junk in your database.
    try:
        db.drop_collection(TEST_COLLECTION)
    except Exception as e:
        fail(f"Search worked but cleanup failed.\n    Details: {e}")
    print("[6/6] Cleaned up the test collection.")

    print("=" * 40)
    print("[OK] ALL CHECKS PASSED — AstraDB is connected and working.")
    print("You're ready for Phase 2 (ingestion pipeline).")


if __name__ == "__main__":
    main()

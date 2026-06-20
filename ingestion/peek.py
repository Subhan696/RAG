"""
Peek — a tiny inspector so you can SEE what's stored in AstraDB.

    .venv\\Scripts\\python.exe -m ingestion.peek

It prints the total chunk count and a few sample rows (text + metadata).
We hide the 768-number vector itself because it's not human-readable.
"""

from .store import get_collection


def main() -> None:
    collection = get_collection()

    # count_documents is exact (estimated_document_count lags and can read 0).
    total = collection.count_documents({}, upper_bound=100000)
    print(f"Collection holds {total} chunk(s).\n")

    print("--- Sample chunks ---")
    # projection={"$vector": False} -> return everything EXCEPT the raw vector.
    for doc in collection.find({}, limit=5, projection={"$vector": False}):
        loc = doc.get("location") or "(no location)"
        snippet = (doc.get("text") or "")[:200].replace("\n", " ")
        print(f"\n_id={doc.get('_id')}")
        print(f"  source='{doc.get('source')}'  type={doc.get('source_type')}  {loc}")
        print(f"  text: {snippet}...")


if __name__ == "__main__":
    main()

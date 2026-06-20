"""
Phase 4 RAG CLI — ask a question, get a grounded, *cited* answer.

    retrieve (AstraDB, ~10)  ->  rerank (keep best ~4)  ->  generate  ->  cite

Usage (from the project root, with the venv Python):

    .venv\\Scripts\\python.exe -m backend.rag "How many vacation days do I get?"

Add --show-chunks to see the reranked chunks and their scores.
This is still plain pipeline code, NOT the LangGraph agent yet (that's Phase 5).
"""

import argparse

from .retriever import retrieve
from .reranker import rerank
from .generator import generate_answer
from .citations import format_with_citations, render_references


def answer_question(question: str, show_chunks: bool = False):
    # 1) RETRIEVE: wide net of candidate chunks from the DB.
    candidates = retrieve(question)

    # 2) RERANK: narrow to the few genuinely most relevant chunks.
    contexts = rerank(question, candidates)

    if show_chunks:
        print("--- Reranked chunks (what the LLM will see) ---")
        for i, c in enumerate(contexts, start=1):
            score = c.get("rerank_score")
            score_str = f"{score:.1f}" if isinstance(score, (int, float)) else "n/a"
            where = f", {c['location']}" if c.get("location") else ""
            print(f"[{i}] rerank={score_str}  {c['source']}{where}")
            print(f"     {c['text'][:120].replace(chr(10), ' ')}...")
        print("-----------------------------------------------\n")

    # 3) GENERATE: grounded answer with inline [n] markers.
    raw_answer = generate_answer(question, contexts)

    # 4) CITE: clean up [n] markers and build a verified source list.
    answer, references = format_with_citations(raw_answer, contexts)
    return answer, references


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the knowledge base a question.")
    parser.add_argument("question", help="Your question, in quotes")
    parser.add_argument("--show-chunks", action="store_true", help="Print reranked chunks too")
    args = parser.parse_args()

    answer, references = answer_question(args.question, show_chunks=args.show_chunks)

    print("Q:", args.question)
    print("\nA:", answer)
    print("\nSources:")
    print(render_references(references))


if __name__ == "__main__":
    main()

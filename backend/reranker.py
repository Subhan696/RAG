"""
Reranker: after vector search returns ~10 candidate chunks, re-order them by
*true relevance* to the question and keep only the best few.

Why bother? Vector similarity is fast but rough — it matches general topic, not
whether a passage actually answers THIS question. A reranker reads each passage
against the question and scores it more carefully. Feeding the LLM 3-4 sharp
chunks instead of 10 fuzzy ones gives better, cheaper, less-distracted answers.

Analogy: vector search is skimming a library shelf for likely books; reranking
is opening each one to check it really covers your question before you read.

Two backends (set RERANK_PROVIDER in .env):
  - "gemini": the LLM scores each passage 0-10 (default, no extra key).
  - "cohere": Cohere's dedicated rerank model (needs COHERE_API_KEY + cohere pkg).
"""

import json
import re
from typing import List, Dict

from ingestion.config import RERANK_PROVIDER, RERANK_TOP_N, COHERE_API_KEY
from .llm import generate_text


def rerank(query: str, chunks: List[Dict], top_n: int = RERANK_TOP_N) -> List[Dict]:
    """Return the top_n most relevant chunks, best first."""
    if not chunks:
        return []
    if RERANK_PROVIDER == "cohere":
        return _cohere_rerank(query, chunks, top_n)
    return _gemini_rerank(query, chunks, top_n)


# ---------------------------------------------------------------- Gemini backend
_RERANK_SYSTEM = (
    "You are a search relevance grader. For each numbered passage, decide how "
    "well it helps answer the user's question. Output ONLY a JSON array of "
    '{"index": <int>, "score": <0-10>} objects — no prose, no code fences. '
    "10 = directly answers it; 0 = unrelated."
)


def _gemini_rerank(query: str, chunks: List[Dict], top_n: int) -> List[Dict]:
    # Build a numbered list of passages for the grader. Don't truncate:
    # chunks are already capped at ~800 tokens, and cutting them off can hide
    # the very part that answers the question (then it gets wrongly scored 0).
    listing = "\n\n".join(
        f"[{i}] {c['text']}" for i, c in enumerate(chunks)
    )
    prompt = f"Question: {query}\n\nPassages:\n{listing}"
    raw = generate_text(prompt, system=_RERANK_SYSTEM, temperature=0.0)

    scores = _parse_scores(raw, n=len(chunks))
    if scores is None:
        # If the model didn't return parseable JSON, fall back to the
        # original vector-search order (still reasonable).
        return chunks[:top_n]

    # Attach scores, sort high-to-low, keep top_n.
    for i, c in enumerate(chunks):
        c["rerank_score"] = scores.get(i, 0)
    ranked = sorted(chunks, key=lambda c: c["rerank_score"], reverse=True)
    return ranked[:top_n]


def _parse_scores(raw: str, n: int):
    """Pull a {index: score} map out of the model's JSON-ish reply, or None."""
    match = re.search(r"\[.*\]", raw, re.DOTALL)  # grab the JSON array
    if not match:
        return None
    try:
        items = json.loads(match.group(0))
        return {
            int(it["index"]): float(it["score"])
            for it in items
            if 0 <= int(it["index"]) < n
        }
    except (json.JSONDecodeError, KeyError, ValueError, TypeError):
        return None


# ---------------------------------------------------------------- Cohere backend
def _cohere_rerank(query: str, chunks: List[Dict], top_n: int) -> List[Dict]:
    if not COHERE_API_KEY:
        raise SystemExit("RERANK_PROVIDER=cohere but COHERE_API_KEY is missing in .env.")
    import cohere  # pip install cohere

    client = cohere.ClientV2(COHERE_API_KEY)
    resp = client.rerank(
        model="rerank-v3.5",
        query=query,
        documents=[c["text"] for c in chunks],
        top_n=min(top_n, len(chunks)),
    )
    ranked: List[Dict] = []
    for result in resp.results:
        c = chunks[result.index]
        c["rerank_score"] = result.relevance_score
        ranked.append(c)
    return ranked

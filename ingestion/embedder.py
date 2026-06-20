"""
Embedder: turn chunk text into vectors using Google's text-embedding-004.

An "embedding" is a list of 768 numbers that captures the *meaning* of a piece
of text. Two passages about the same topic get similar number-lists, even if
they use different words. That's what lets us search by meaning later.

Note the `task_type`:
  - "retrieval_document"  when embedding chunks we STORE   (this file, Phase 2)
  - "retrieval_query"     when embedding a user's QUESTION (Phase 3)
Telling the model which side you're on measurably improves search quality.
"""

from typing import List

import google.generativeai as genai

from .config import GOOGLE_API_KEY, EMBEDDING_MODEL, EMBEDDING_DIM, require_gemini

# Gemini accepts up to 100 texts per embedding request; batch to stay under it.
_BATCH = 100


def embed_texts(texts: List[str], task_type: str = "retrieval_document") -> List[List[float]]:
    """Return one 768-number vector per input text, in the same order."""
    require_gemini()
    genai.configure(api_key=GOOGLE_API_KEY)

    vectors: List[List[float]] = []
    for start in range(0, len(texts), _BATCH):
        batch = texts[start:start + _BATCH]
        resp = genai.embed_content(
            model=EMBEDDING_MODEL,
            content=batch,
            task_type=task_type,
            output_dimensionality=EMBEDDING_DIM,  # force 768 to match the DB collection
        )
        # When `content` is a list, the API returns {"embedding": [[...], [...]]}.
        vectors.extend(resp["embedding"])
    return vectors


def embed_query(text: str) -> List[float]:
    """Embed a single user question (used starting in Phase 3)."""
    return embed_texts([text], task_type="retrieval_query")[0]

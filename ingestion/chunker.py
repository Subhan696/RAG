"""
Chunker: cut the big document units into smaller, evenly-sized chunks.

Why chunk at all? Two reasons:
  1. An embedding model captures meaning best from a focused passage, not a
     whole 50-page document squashed into one vector.
  2. When we answer a question, we want to hand the LLM the few *relevant*
     paragraphs, not the entire file.

We use "recursive character splitting": it tries to split on paragraph breaks
first, then sentences, then words — so chunks end at natural boundaries instead
of mid-word. Size is measured in tokens (~3/4 of a word) using tiktoken.
"""

from typing import List, Dict

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_TOKENS

# tiktoken's "cl100k_base" is a fast, standard tokenizer. We use it just to
# *measure* chunk sizes consistently; it doesn't need to match Gemini exactly.
_encoder = tiktoken.get_encoding("cl100k_base")

_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base",
    chunk_size=CHUNK_SIZE_TOKENS,
    chunk_overlap=CHUNK_OVERLAP_TOKENS,
)


def count_tokens(text: str) -> int:
    return len(_encoder.encode(text))


def _location(meta: Dict) -> str:
    """A short, human-readable 'where from' string used in citations."""
    if meta.get("page") is not None:
        return f"p. {meta['page']}"
    if meta.get("section"):
        return f"section: {meta['section']}"
    return ""


def chunk_units(units: List[Dict]) -> List[Dict]:
    """
    Take loader output (units) and return chunks. Each chunk carries forward
    its unit's metadata, plus a running chunk_index and a 'location' label.
    """
    chunks: List[Dict] = []
    idx = 0
    for unit in units:
        for piece in _splitter.split_text(unit["text"]):
            meta = dict(unit["metadata"])      # copy so units don't share state
            meta["chunk_index"] = idx
            meta["location"] = _location(meta)
            chunks.append({"text": piece, "metadata": meta})
            idx += 1
    return chunks

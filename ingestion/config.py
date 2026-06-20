"""
Central configuration: loads secrets from .env and defines the knobs
(chunk size, embedding model, etc.) that the rest of the pipeline reads.

Keeping all settings in one place means you change them here, once,
instead of hunting through every file.
"""

import os
from dotenv import load_dotenv

# Load variables from the .env file in the project root into the environment.
load_dotenv()

# --- AstraDB (vector database) ---
ASTRA_DB_API_ENDPOINT = os.getenv("ASTRA_DB_API_ENDPOINT", "").strip()
ASTRA_DB_APPLICATION_TOKEN = os.getenv("ASTRA_DB_APPLICATION_TOKEN", "").strip()
ASTRA_DB_KEYSPACE = os.getenv("ASTRA_DB_KEYSPACE", "default_keyspace").strip()
ASTRA_DB_COLLECTION = os.getenv("ASTRA_DB_COLLECTION", "company_knowledge").strip()

# --- Gemini (embeddings + LLM) ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "").strip()

# Google's current embedding model. It can output vectors of several sizes;
# we ask for 768 numbers via `output_dimensionality` (see embedder.py).
# If you ever swap to OpenAI's text-embedding-3-small, that's 1536 numbers,
# and you'd change both of these together (the DB collection must match).
EMBEDDING_MODEL = "models/gemini-embedding-001"
EMBEDDING_DIM = 768

# --- LLM (text generation) ---
# Swap providers by changing LLM_PROVIDER in .env to "openai" (see backend/llm.py).
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
# Configurable via .env. Default is gemini-2.5-flash-lite: it has the most
# generous FREE daily quota of the current models (others were capped at ~20/day
# or 0 on this key). Each RAG query spends ~2 calls (rerank + generate), so the
# daily budget matters. Bump to models/gemini-2.5-flash for higher quality if
# you enable billing.
GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "models/gemini-2.5-flash-lite").strip()

# How many chunks to pull from the DB, then how many the reranker keeps.
RETRIEVE_K = 10        # wide net: vector search returns this many candidates
RERANK_TOP_N = 4       # reranker narrows to this many best chunks for the LLM

# --- Reranking ---
# "gemini" = ask the LLM to score relevance (no extra key needed).
# "cohere" = use Cohere's purpose-built reranker (needs COHERE_API_KEY +
#            `pip install cohere`). Switch via RERANK_PROVIDER in .env.
RERANK_PROVIDER = os.getenv("RERANK_PROVIDER", "gemini").strip().lower()
COHERE_API_KEY = os.getenv("COHERE_API_KEY", "").strip()

# --- Relevance gate (Phase 5 agent) ---
# After reranking, if the best chunk scores below this, the agent decides the
# answer isn't in the knowledge base and skips generation. Scales differ per
# reranker: Gemini scores 0-10, Cohere scores 0-1.
RELEVANCE_MIN = 0.3 if RERANK_PROVIDER == "cohere" else 4.0

# --- Chunking knobs ---
# A "token" is roughly 3/4 of a word. 800 tokens ~= 600 words ~= 1.5 pages.
# Overlap repeats the last 100 tokens of one chunk at the start of the next,
# so a sentence split across a boundary isn't lost.
CHUNK_SIZE_TOKENS = 800
CHUNK_OVERLAP_TOKENS = 100


def require_astra() -> None:
    """Stop early with a clear message if AstraDB creds are missing."""
    if not ASTRA_DB_API_ENDPOINT or not ASTRA_DB_APPLICATION_TOKEN:
        raise SystemExit(
            "Missing AstraDB credentials. Fill ASTRA_DB_API_ENDPOINT and "
            "ASTRA_DB_APPLICATION_TOKEN in your .env file."
        )


def require_gemini() -> None:
    """Stop early with a clear message if the Gemini key is missing."""
    if not GOOGLE_API_KEY:
        raise SystemExit(
            "Missing GOOGLE_API_KEY in .env. Get a free key at "
            "https://aistudio.google.com/app/apikey  (needed to create embeddings)."
        )

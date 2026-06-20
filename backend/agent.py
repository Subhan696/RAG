"""
Phase 5 — the LangGraph agent.

Until now the pipeline was a straight line: retrieve -> rerank -> generate.
An *agent* graph adds decision points (branches), so the bot can take different
paths depending on the question. We build it from explicit NODES connected by
EDGES; some edges are CONDITIONAL (a function picks the next node).

The graph:

    analyze ─(smalltalk)─────────────────────────► smalltalk ─► END
        │
     (retrieve)
        ▼
    retrieve ─► rerank ─► relevance ─(relevant)─► generate ─► END
                              │
                          (not relevant)
                              ▼
                          cant_answer ─► END

WHAT IS "STATE"?  A shared dictionary that flows through the graph. Each node
reads what it needs and returns the fields it wants to add/update — like a form
passed desk to desk, each clerk filling in their part. That's `AgentState`.

Quota-aware design: small talk and "can't answer" use NO LLM calls; only a real,
relevant question spends calls (one to rerank, one to generate).
"""

import argparse
from typing import List, Dict, TypedDict

from langgraph.graph import StateGraph, END

from ingestion.config import RELEVANCE_MIN
from .retriever import retrieve
from .reranker import rerank
from .generator import generate_answer, CANT_ANSWER
from .citations import format_with_citations, render_references


# ── The shared state that flows between nodes ────────────────────────────────
class AgentState(TypedDict, total=False):
    question: str            # the user's input (set at start)
    route: str               # "smalltalk" or "retrieve" (set by analyze)
    candidates: List[Dict]   # chunks from vector search
    contexts: List[Dict]     # chunks kept after reranking
    is_relevant: bool        # did anything clear the relevance bar?
    answer: str              # final answer text
    references: List[Dict]   # verified citations


# Greetings/closings we can answer without touching the knowledge base.
_SMALL_TALK = {
    "hi", "hello", "hey", "yo", "thanks", "thank you", "thx", "ok", "okay",
    "bye", "goodbye", "good morning", "good afternoon", "good evening",
    "how are you", "what can you do", "help",
}


# ── Nodes (each takes state, returns the fields it changed) ───────────────────
def analyze_query(state: AgentState) -> AgentState:
    """Decide whether this needs the knowledge base or is just small talk."""
    q = state["question"].strip().lower().rstrip("!.?")
    route = "smalltalk" if (q in _SMALL_TALK or len(q) <= 2) else "retrieve"
    return {"route": route}


def retrieve_node(state: AgentState) -> AgentState:
    """Vector search: pull the candidate chunks from AstraDB."""
    return {"candidates": retrieve(state["question"])}


def rerank_node(state: AgentState) -> AgentState:
    """Keep only the few most relevant chunks."""
    return {"contexts": rerank(state["question"], state["candidates"])}


def relevance_node(state: AgentState) -> AgentState:
    """Is anything actually relevant enough to answer from?"""
    contexts = state.get("contexts", [])
    scores = [c.get("rerank_score") for c in contexts if c.get("rerank_score") is not None]
    if scores:
        is_relevant = max(scores) >= RELEVANCE_MIN
    else:
        # Reranker gave no scores (fallback) — don't block; trust we have chunks.
        is_relevant = bool(contexts)
    return {"is_relevant": is_relevant}


def generate_node(state: AgentState) -> AgentState:
    """Write the grounded answer and attach verified citations."""
    raw = generate_answer(state["question"], state["contexts"])
    answer, references = format_with_citations(raw, state["contexts"])
    return {"answer": answer, "references": references}


def smalltalk_node(state: AgentState) -> AgentState:
    """Canned, no-LLM reply for greetings — explains what the bot does."""
    return {
        "answer": (
            "Hi! I'm your company knowledge assistant. Ask me a question about "
            "the documents that have been added, and I'll answer with sources."
        ),
        "references": [],
    }


def cant_answer_node(state: AgentState) -> AgentState:
    """Nothing relevant was found — refuse instead of guessing."""
    return {"answer": CANT_ANSWER, "references": []}


# ── Conditional routers (return the name of the branch to take) ──────────────
def route_after_analyze(state: AgentState) -> str:
    return state["route"]                       # "smalltalk" or "retrieve"


def route_after_relevance(state: AgentState) -> str:
    return "generate" if state["is_relevant"] else "cant"


# ── Build & compile the graph (done once at import) ──────────────────────────
def build_agent():
    g = StateGraph(AgentState)

    g.add_node("analyze", analyze_query)
    g.add_node("retrieve", retrieve_node)
    g.add_node("rerank", rerank_node)
    g.add_node("relevance", relevance_node)
    g.add_node("generate", generate_node)
    g.add_node("smalltalk", smalltalk_node)
    g.add_node("cant_answer", cant_answer_node)

    g.set_entry_point("analyze")
    g.add_conditional_edges("analyze", route_after_analyze,
                            {"smalltalk": "smalltalk", "retrieve": "retrieve"})
    g.add_edge("retrieve", "rerank")
    g.add_edge("rerank", "relevance")
    g.add_conditional_edges("relevance", route_after_relevance,
                            {"generate": "generate", "cant": "cant_answer"})
    g.add_edge("generate", END)
    g.add_edge("smalltalk", END)
    g.add_edge("cant_answer", END)

    return g.compile()


# Compile once; reuse for every question.
AGENT = build_agent()


def ask(question: str) -> AgentState:
    """Run the agent on one question and return the final state."""
    return AGENT.invoke({"question": question})


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the RAG agent a question.")
    parser.add_argument("question", help="Your question, in quotes")
    args = parser.parse_args()

    result = ask(args.question)

    # Show the decision path so you can see the agent 'thinking'.
    path = result.get("route", "?")
    if path == "retrieve":
        path += " -> relevant" if result.get("is_relevant") else " -> NOT relevant"
    print(f"[agent path: {path}]\n")

    print("Q:", args.question)
    print("\nA:", result.get("answer", ""))
    print("\nSources:")
    print(render_references(result.get("references", [])))


if __name__ == "__main__":
    main()

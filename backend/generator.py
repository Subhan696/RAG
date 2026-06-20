"""
Generator: take the retrieved chunks + the question, and ask the LLM to write a
grounded answer.

The whole anti-hallucination trick lives in the SYSTEM instruction below:
we tell the model to answer ONLY from the supplied context and to admit when
the answer isn't there. We also number the chunks [1], [2]... and ask it to
cite them, which sets up proper citations in Phase 4.
"""

from typing import List, Dict

from .llm import generate_text

SYSTEM = (
    "You are a company knowledge assistant. Answer the user's question using "
    "ONLY the information in the provided context passages. "
    "If the answer is not contained in the context, reply exactly: "
    "\"I don't know based on the provided documents.\" "
    "Do not use outside knowledge or guess. Be concise and factual. "
    "When you use a passage, cite it inline with its number in square brackets, e.g. [1]."
)

# Phrase we tell the model to use when it can't answer — handy for detection.
CANT_ANSWER = "I don't know based on the provided documents."


def build_prompt(question: str, contexts: List[Dict]) -> str:
    """Lay out the numbered context passages followed by the question."""
    blocks = []
    for i, c in enumerate(contexts, start=1):
        where = f", {c['location']}" if c.get("location") else ""
        header = f"[{i}] (source: {c['source']}{where})"
        blocks.append(f"{header}\n{c['text']}")
    context_text = "\n\n".join(blocks) if blocks else "(no context found)"
    return f"Context passages:\n{context_text}\n\nQuestion: {question}"


def generate_answer(question: str, contexts: List[Dict]) -> str:
    """Produce a grounded answer string from the question and chunks."""
    prompt = build_prompt(question, contexts)
    return generate_text(prompt, system=SYSTEM)

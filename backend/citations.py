"""
Citations: turn the LLM's inline [n] markers into a clean, verified source list.

The model is told to cite passages as [1], [2]... but it sometimes invents a
number that doesn't exist (you saw it cite [2] when only [1] was given). This
module fixes that by:
  1. Keeping only citation numbers that actually match a real passage.
  2. Renumbering them 1,2,3... in the order they first appear, so the answer
     and the source list always line up.
  3. Building a references list mapping each number to filename + page/section.
"""

import re
from typing import List, Dict, Tuple

_CITE = re.compile(r"\[(\d+)\]")


def format_with_citations(answer: str, contexts: List[Dict]) -> Tuple[str, List[Dict]]:
    """
    Returns (clean_answer, references).
    `references` is a list of {"n": 1, "source": ..., "location": ...}.
    """
    # 1) Collect valid citation numbers in order of first appearance.
    used_order: List[int] = []
    for match in _CITE.finditer(answer):
        n = int(match.group(1))
        if 1 <= n <= len(contexts) and n not in used_order:
            used_order.append(n)

    # 2) Map each original number to a clean sequential one (1,2,3...).
    remap = {old: i + 1 for i, old in enumerate(used_order)}

    def _replace(match: re.Match) -> str:
        n = int(match.group(1))
        return f"[{remap[n]}]" if n in remap else ""  # drop bogus citations

    clean_answer = _CITE.sub(_replace, answer)
    clean_answer = re.sub(r"\s+([.,;])", r"\1", clean_answer)  # tidy " ." -> "."
    clean_answer = re.sub(r"[ ]{2,}", " ", clean_answer).strip()

    # 3) Build the references list in the new numbering order.
    references: List[Dict] = []
    for old in used_order:
        c = contexts[old - 1]
        references.append({
            "n": remap[old],
            "source": c.get("source", "unknown"),
            "location": c.get("location", ""),
        })
    return clean_answer, references


def render_references(references: List[Dict]) -> str:
    """Pretty-print references for the CLI."""
    if not references:
        return "(no sources cited)"
    lines = []
    for ref in references:
        loc = f", {ref['location']}" if ref.get("location") else ""
        lines.append(f"[{ref['n']}] {ref['source']}{loc}")
    return "\n".join(lines)

"""
LLM wrapper: one small function the rest of the app calls to get text from a
language model. Keeping it isolated here is what makes the model *swappable* —
to move from Gemini to OpenAI you change only this file (and the .env setting),
not the agent logic.
"""

from ingestion.config import (
    LLM_PROVIDER,
    GOOGLE_API_KEY,
    GEMINI_CHAT_MODEL,
    require_gemini,
)


def generate_text(prompt: str, system: str | None = None, temperature: float = 0.2) -> str:
    """
    Send `prompt` to the configured LLM and return its text reply.
    `system` is a high-level instruction about how to behave.
    `temperature` controls randomness — low (0.2) keeps answers factual.
    """
    if LLM_PROVIDER == "gemini":
        return _gemini(prompt, system, temperature)
    if LLM_PROVIDER == "openai":
        return _openai(prompt, system, temperature)
    raise SystemExit(f"Unknown LLM_PROVIDER '{LLM_PROVIDER}' (use 'gemini' or 'openai').")


def _gemini(prompt: str, system: str | None, temperature: float) -> str:
    import time
    import google.generativeai as genai
    from google.api_core.exceptions import ResourceExhausted

    require_gemini()
    genai.configure(api_key=GOOGLE_API_KEY)
    model = genai.GenerativeModel(GEMINI_CHAT_MODEL, system_instruction=system)

    # Retry the per-MINUTE rate limit with exponential backoff. The per-DAY
    # quota can't be waited out in a loop, so we stop and explain instead.
    for attempt in range(4):
        try:
            resp = model.generate_content(
                prompt,
                generation_config={"temperature": temperature},
            )
            return (resp.text or "").strip()
        except ResourceExhausted as e:
            if "PerDay" in str(e):
                raise SystemExit(
                    f"Gemini free-tier DAILY quota is used up for {GEMINI_CHAT_MODEL}. "
                    "Options: wait until tomorrow, set a different GEMINI_CHAT_MODEL in "
                    ".env (e.g. models/gemini-2.5-flash-lite), use Cohere for reranking "
                    "(RERANK_PROVIDER=cohere) to halve Gemini calls, or enable billing."
                )
            if attempt == 3:
                raise SystemExit("Gemini is rate-limited (per-minute). Wait ~30s and retry.")
            time.sleep(3 * 2 ** attempt)  # 3s, 6s, 12s
    return ""  # unreachable


def _openai(prompt: str, system: str | None, temperature: float) -> str:
    # To enable: pip install openai, set OPENAI_API_KEY in .env, and
    # LLM_PROVIDER=openai. Left as a stub so the swap path is obvious.
    import os
    from openai import OpenAI

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    resp = client.chat.completions.create(
        model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        messages=messages,
        temperature=temperature,
    )
    return (resp.choices[0].message.content or "").strip()

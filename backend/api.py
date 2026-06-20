"""
Phase 6 — FastAPI backend.

Exposes the RAG agent over HTTP so a web page (or any client) can use it:

    GET  /            -> the chat web page (frontend/index.html)
    POST /upload      -> add a document (file upload OR a URL) to the knowledge base
    POST /chat        -> ask a question; returns answer + citations
    GET  /sources     -> list documents currently in the knowledge base

Run it:
    .venv\\Scripts\\python.exe -m uvicorn backend.api:app --port 8000
Then open http://localhost:8000 in your browser.
"""

import os
import shutil
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ingestion.pipeline import ingest_source
from ingestion.store import get_collection
from backend.agent import ask

# Project paths
ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend" / "index.html"
UPLOAD_DIR = ROOT / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXT = {".pdf", ".docx", ".txt"}

app = FastAPI(title="Company Knowledge RAG Agent")

# Allow the page to call the API even if opened from a different origin/port.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


# ── Request/response models (define the JSON shapes) ─────────────────────────
class ChatRequest(BaseModel):
    question: str


class Reference(BaseModel):
    n: int
    source: str
    location: str = ""


class ChatResponse(BaseModel):
    answer: str
    references: List[Reference]
    path: str  # which route the agent took (for transparency)


# ── Routes ───────────────────────────────────────────────────────────────────
@app.get("/")
def home():
    """Serve the single-page chat UI."""
    return FileResponse(FRONTEND)


@app.post("/upload")
async def upload(file: Optional[UploadFile] = File(None), url: Optional[str] = Form(None)):
    """
    Add a document to the knowledge base. Send EITHER a file (multipart) OR a
    `url` form field. Runs the ingestion pipeline and returns how many chunks
    were stored.
    """
    if url:
        try:
            result = ingest_source(url.strip())
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Could not ingest URL: {e}")
        return result

    if file is not None:
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in ALLOWED_EXT:
            raise HTTPException(status_code=400, detail=f"Unsupported file type '{ext}'. Use PDF, DOCX, or TXT.")
        # Save the upload to disk, then ingest it.
        dest = UPLOAD_DIR / os.path.basename(file.filename)
        with open(dest, "wb") as out:
            shutil.copyfileobj(file.file, out)
        try:
            result = ingest_source(str(dest))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Could not ingest file: {e}")
        return result

    raise HTTPException(status_code=400, detail="Provide a file or a url.")


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Ask the agent a question; returns the grounded answer + citations."""
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is empty.")

    state = ask(question)

    # Re-derive the path label the same way the CLI does.
    path = state.get("route", "?")
    if path == "retrieve":
        path += " -> relevant" if state.get("is_relevant") else " -> not relevant"

    return ChatResponse(
        answer=state.get("answer", ""),
        references=[Reference(**r) for r in state.get("references", [])],
        path=path,
    )


@app.get("/sources")
def sources():
    """List the distinct document names currently in the knowledge base."""
    try:
        collection = get_collection()
        names = collection.distinct("source")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"sources": sorted(n for n in names if n)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

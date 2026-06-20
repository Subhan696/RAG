"""
Loaders: turn a raw source (PDF / DOCX / TXT / website URL) into a list of
"document units" — pieces of text with metadata attached.

A unit is just a dict:
    {"text": "...", "metadata": {"source": "...", "source_type": "...", "page": 3}}

We keep page numbers (PDF) or section headings (DOCX) here so that later,
when the bot cites an answer, it can say *exactly* where it came from.
The chunker (next step) will cut these units into smaller, evenly-sized chunks
but preserve this metadata.
"""

import os
import re
from typing import List, Dict
from urllib.parse import urlparse

import fitz  # PyMuPDF
import requests
from bs4 import BeautifulSoup
from docx import Document


def _clean(text: str) -> str:
    """Collapse runs of whitespace/blank lines so chunks aren't full of gaps."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf(path: str) -> List[Dict]:
    """One unit per page, tagged with its page number (best for citations)."""
    units = []
    source = os.path.basename(path)
    with fitz.open(path) as doc:
        for i, page in enumerate(doc):
            text = _clean(page.get_text("text"))
            if text:  # skip blank/image-only pages
                units.append({
                    "text": text,
                    "metadata": {"source": source, "source_type": "pdf", "page": i + 1},
                })
    return units


def load_docx(path: str) -> List[Dict]:
    """
    Word docs have no fixed 'pages', so we group text by the nearest heading
    and record that heading as the 'section' for citations.
    """
    source = os.path.basename(path)
    doc = Document(path)
    units: List[Dict] = []
    current_section = None
    buffer: List[str] = []

    def flush():
        text = _clean("\n".join(buffer))
        if text:
            units.append({
                "text": text,
                "metadata": {"source": source, "source_type": "docx", "section": current_section},
            })
        buffer.clear()

    for para in doc.paragraphs:
        style = (para.style.name or "") if para.style else ""
        if style.startswith("Heading") and para.text.strip():
            flush()                       # close out the previous section
            current_section = para.text.strip()
        else:
            buffer.append(para.text)
    flush()                               # don't forget the last section

    # If the doc had no headings at all, we still produced one unit above.
    return units


def load_txt(path: str) -> List[Dict]:
    """Plain text: a single unit. Handy for quick testing."""
    source = os.path.basename(path)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = _clean(f.read())
    return [{"text": text, "metadata": {"source": source, "source_type": "txt"}}] if text else []


def load_url(url: str) -> List[Dict]:
    """Scrape a web page: strip menus/scripts, keep the readable text."""
    resp = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0 (RAG-ingest)"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    # Remove non-content elements so we don't embed navbars and cookie banners.
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "aside"]):
        tag.decompose()
    title = soup.title.string.strip() if soup.title and soup.title.string else url
    text = _clean(soup.get_text(separator="\n"))
    if not text:
        return []
    return [{
        "text": text,
        "metadata": {"source": url, "source_type": "url", "section": title},
    }]


def load_source(path_or_url: str) -> List[Dict]:
    """Dispatch to the right loader based on URL scheme or file extension."""
    if urlparse(path_or_url).scheme in ("http", "https"):
        return load_url(path_or_url)

    ext = os.path.splitext(path_or_url)[1].lower()
    if ext == ".pdf":
        return load_pdf(path_or_url)
    if ext == ".docx":
        return load_docx(path_or_url)
    if ext == ".txt":
        return load_txt(path_or_url)
    raise SystemExit(f"Unsupported source: {path_or_url} (use .pdf, .docx, .txt, or an http/https URL)")

"""Robust PDF text extraction with multiple fallbacks.

Tries fast text-layer extractors first (PyPDF2, pdfplumber, PyMuPDF), then OCR
as a last resort for scanned papers.  The structured variant returns metadata
(page count, backend used, whether text was truncated) so callers can track
quality; a thin text-only wrapper preserves backward compatibility.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

MIN_TEXT_LEN = 50
DEFAULT_MAX_CHARS = 40_000  # enough for methodology + tables in most papers


@dataclass
class IngestResult:
    """Structured output from PDF text extraction."""

    text: str
    n_pages: int
    chars: int
    backend: str
    truncated: bool

    def __bool__(self) -> bool:
        return len(self.text.strip()) >= MIN_TEXT_LEN


# ---------------------------------------------------------------------------
# Backend extractors — each returns (text, n_pages, truncated)
# ---------------------------------------------------------------------------

def _pypdf2(filepath: str, max_chars: int) -> tuple[str, int, bool]:
    import PyPDF2

    text = ""
    with open(filepath, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        n_pages = len(reader.pages)
        for page in reader.pages:
            text += page.extract_text() or ""
            if len(text) >= max_chars:
                break
    truncated = len(text) > max_chars
    return text[:max_chars].strip(), n_pages, truncated


def _pdfplumber(filepath: str, max_chars: int) -> tuple[str, int, bool]:
    import pdfplumber

    text = ""
    with pdfplumber.open(filepath) as pdf:
        n_pages = len(pdf.pages)
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text += t + "\n"
            if len(text) >= max_chars:
                break
    truncated = len(text) > max_chars
    return text[:max_chars].strip(), n_pages, truncated


def _pymupdf(filepath: str, max_chars: int) -> tuple[str, int, bool]:
    import fitz  # PyMuPDF

    text = ""
    doc = fitz.open(filepath)
    try:
        n_pages = len(doc)
        for page in doc:
            text += page.get_text()
            if len(text) >= max_chars:
                break
    finally:
        doc.close()
    truncated = len(text) > max_chars
    return text[:max_chars].strip(), n_pages, truncated


def _ocr_pymupdf(filepath: str, max_chars: int) -> tuple[str, int, bool]:
    try:
        import io
        import fitz
        import pytesseract
        from PIL import Image
    except ImportError:
        return "", 0, False
    text = ""
    n_pages = 0
    try:
        doc = fitz.open(filepath)
        try:
            n_pages = len(doc)
            matrix = fitz.Matrix(2, 2)
            for i in range(min(20, n_pages)):
                pix = doc[i].get_pixmap(matrix=matrix, alpha=False)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                text += pytesseract.image_to_string(img) + "\n"
                if len(text) >= max_chars:
                    break
        finally:
            doc.close()
    except Exception:
        return "", 0, False
    truncated = len(text) > max_chars
    return text[:max_chars].strip(), n_pages, truncated


_EXTRACTORS = [
    ("PyPDF2", _pypdf2),
    ("pdfplumber", _pdfplumber),
    ("PyMuPDF", _pymupdf),
    ("OCR", _ocr_pymupdf),
]


def extract_pdf_structured(
    filepath: str,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> IngestResult:
    """Extract text from a PDF and return structured metadata.

    Tries multiple backends in order; returns the first that yields usable text.
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(filepath)

    for name, fn in _EXTRACTORS:
        try:
            text, n_pages, truncated = fn(filepath, max_chars)
        except Exception:
            continue
        if text and len(text.strip()) >= MIN_TEXT_LEN:
            return IngestResult(
                text=text,
                n_pages=n_pages,
                chars=len(text),
                backend=name,
                truncated=truncated,
            )

    return IngestResult(text="", n_pages=0, chars=0, backend="none", truncated=False)


def extract_text_from_pdf(
    filepath: str,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> str:
    """Backward-compatible wrapper: returns plain text string.

    All existing callers (pipeline, CLI, tests) continue to work unchanged.
    """
    return extract_pdf_structured(filepath, max_chars=max_chars).text

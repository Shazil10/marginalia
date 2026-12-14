"""Page-preserving text ingestion for research extraction; never truncate."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from PyPDF2 import PdfReader


@dataclass(frozen=True)
class PaperDocument:
    path: str
    sha256: str
    pages: tuple[str, ...]

    def prompt_text(self) -> str:
        return "\n\n".join(
            f"[PDF PAGE {i}]\n{text or '[NO EXTRACTABLE TEXT]'}"
            for i, text in enumerate(self.pages, start=1)
        )


def read_paper_document(path: str) -> PaperDocument:
    """Read every page's text layer. Images/formulas still need visual review."""
    source = Path(path)
    reader = PdfReader(str(source))
    pages = tuple(page.extract_text() or "" for page in reader.pages)
    if not pages or sum(len(p.strip()) for p in pages) < 50:
        raise ValueError("PDF has insufficient extractable text; OCR/visual review required")
    return PaperDocument(str(source), sha256(source.read_bytes()).hexdigest(), pages)

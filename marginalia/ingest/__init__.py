"""Document ingestion (PDF -> text)."""

from marginalia.ingest.pdf import extract_text_from_pdf, extract_pdf_structured, IngestResult

__all__ = ["extract_text_from_pdf", "extract_pdf_structured", "IngestResult"]

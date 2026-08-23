"""PDF text extraction with a deterministic fallback chain."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import pdfplumber
from pypdf import PdfReader

from corpus_analysis.models import ExtractionResult
from corpus_analysis.text_processing import normalize_text

PdfExtractor = Callable[[Path], str]
NamedExtractor = tuple[str, PdfExtractor]


def extract_with_pdfplumber(pdf_path: Path) -> str:
    pages: list[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            if page_text := page.extract_text():
                pages.append(page_text)
    return "\n".join(pages)


def extract_with_pypdf(pdf_path: Path) -> str:
    pages: list[str] = []
    with pdf_path.open("rb") as stream:
        reader = PdfReader(stream)
        for page in reader.pages:
            if page_text := page.extract_text():
                pages.append(page_text)
    return "\n".join(pages)


DEFAULT_EXTRACTORS: tuple[NamedExtractor, ...] = (
    ("pdfplumber", extract_with_pdfplumber),
    ("pypdf", extract_with_pypdf),
)


def _short_error(error: Exception) -> str:
    message = " ".join(str(error).split())
    detail = message or error.__class__.__name__
    return detail[:300]


def extract_text_from_pdf(
    pdf_path: Path,
    min_text_length: int = 80,
    extractors: Sequence[NamedExtractor] = DEFAULT_EXTRACTORS,
) -> ExtractionResult:
    """Try each extractor until it returns enough normalized text."""

    if min_text_length < 1:
        raise ValueError("min_text_length must be at least 1")
    if not extractors:
        raise ValueError("At least one PDF extractor is required")

    errors: list[str] = []
    for name, extractor in extractors:
        try:
            text = normalize_text(extractor(pdf_path))
        except Exception as error:  # A corrupt PDF must not stop the full corpus.
            errors.append(f"{name}: {_short_error(error)}")
            continue

        if len(text) >= min_text_length:
            return ExtractionResult(text=text, method=name, errors=tuple(errors))
        errors.append(f"{name}: only {len(text)} normalized characters")

    return ExtractionResult(text="", method=None, errors=tuple(errors))

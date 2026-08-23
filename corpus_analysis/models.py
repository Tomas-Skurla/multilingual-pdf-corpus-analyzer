"""Shared data models for the analysis pipeline."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True, slots=True)
class AnalysisConfig:
    """Runtime options for a corpus analysis."""

    corpus_dir: Path
    output_dir: Path
    metadata_file: Path | None = None
    min_text_length: int = 80
    normalization_base: int = 10_000
    max_contexts_per_term: int = 5
    recursive: bool = True
    export_csv: bool = True

    def __post_init__(self) -> None:
        if self.min_text_length < 1:
            raise ValueError("min_text_length must be at least 1")
        if self.normalization_base < 1:
            raise ValueError("normalization_base must be at least 1")
        if self.max_contexts_per_term < 0:
            raise ValueError("max_contexts_per_term cannot be negative")


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """Normalized output from the PDF extraction fallback chain."""

    text: str
    method: str | None
    errors: tuple[str, ...] = ()

    @property
    def succeeded(self) -> bool:
        return self.method is not None

    @property
    def status(self) -> str:
        if self.succeeded:
            return "OK"
        details = "; ".join(self.errors) if self.errors else "unknown extraction error"
        return f"Extraction failed ({details})"


@dataclass(slots=True)
class CorpusAnalysisResult:
    """All tabular results and aggregate statistics from one run."""

    pdf_files: tuple[str, ...]
    processed_documents: int
    total_words: int
    category_counts: Counter[str]
    documents: pd.DataFrame
    terms_by_document: pd.DataFrame
    categories_by_document: pd.DataFrame
    contexts: pd.DataFrame
    corpus_summary: pd.DataFrame
    problematic_files: pd.DataFrame
    no_match_files: pd.DataFrame
    dictionary: pd.DataFrame

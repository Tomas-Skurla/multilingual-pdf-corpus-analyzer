"""Core corpus-analysis pipeline.

The functions in this module separate pure document analysis from filesystem
orchestration. That keeps the counting rules testable without requiring PDFs.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from corpus_analysis.dictionary import DEFAULT_DICTIONARY, TermDefinition, TermDictionary
from corpus_analysis.models import AnalysisConfig, CorpusAnalysisResult, ExtractionResult
from corpus_analysis.pdf_extraction import extract_text_from_pdf
from corpus_analysis.text_processing import (
    compile_dictionary,
    count_words,
    find_contexts,
    split_sentences,
)

LOGGER = logging.getLogger(__name__)
CompiledDictionary = Mapping[str, Sequence[tuple[TermDefinition, re.Pattern[str]]]]
ExtractionFunction = Callable[[Path, int], ExtractionResult]


@dataclass(slots=True)
class DocumentAnalysis:
    document_row: dict[str, Any]
    term_rows: list[dict[str, Any]]
    category_rows: list[dict[str, Any]]
    context_rows: list[dict[str, Any]]
    term_counts: Counter[tuple[str, str]]
    category_counts: Counter[str]
    term_presence: set[tuple[str, str]]
    category_presence: set[str]


def safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def discover_pdf_files(corpus_dir: Path, recursive: bool = True) -> list[Path]:
    """Return PDFs in deterministic relative-path order."""

    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"Corpus directory does not exist: {corpus_dir}")

    candidates = corpus_dir.rglob("*") if recursive else corpus_dir.iterdir()
    pdf_files = [path for path in candidates if path.is_file() and path.suffix.casefold() == ".pdf"]
    return sorted(pdf_files, key=lambda path: path.relative_to(corpus_dir).as_posix().casefold())


def load_metadata(metadata_file: Path | None) -> pd.DataFrame | None:
    if metadata_file is None:
        return None
    if not metadata_file.is_file():
        raise FileNotFoundError(f"Metadata file does not exist: {metadata_file}")

    metadata = pd.read_csv(metadata_file, sep=None, engine="python")
    metadata.columns = [str(column).strip() for column in metadata.columns]
    if "Subor" not in metadata.columns:
        raise ValueError("Metadata must contain a 'Subor' column")

    metadata["Subor"] = metadata["Subor"].astype(str).str.strip()
    duplicates = metadata.loc[metadata["Subor"].duplicated(), "Subor"].unique()
    if len(duplicates):
        duplicate_list = ", ".join(sorted(str(item) for item in duplicates))
        raise ValueError(f"Metadata contains duplicate 'Subor' values: {duplicate_list}")
    return metadata


def analyze_document(
    *,
    filename: str,
    text: str,
    extraction_method: str,
    compiled_dictionary: CompiledDictionary,
    normalization_base: int,
    max_contexts_per_term: int,
) -> DocumentAnalysis:
    """Count all configured terms in one normalized document.

    Dictionary entries are measured independently. Consequently, nested entries
    such as ``incident`` and ``incident response`` may both count the same text
    span. This is deliberate and documented because rows represent term
    frequencies, not unique semantic events.
    """

    word_count = count_words(text)
    if word_count == 0:
        raise ValueError("A document must contain at least one countable word")

    sentences = split_sentences(text)
    term_rows: list[dict[str, Any]] = []
    category_rows: list[dict[str, Any]] = []
    context_rows: list[dict[str, Any]] = []
    term_counts: Counter[tuple[str, str]] = Counter()
    category_counts: Counter[str] = Counter()
    term_presence: set[tuple[str, str]] = set()
    category_presence: set[str] = set()

    for category, definitions in compiled_dictionary.items():
        for definition, pattern in definitions:
            frequency = sum(1 for _ in pattern.finditer(text))
            if frequency == 0:
                continue

            key = (category, definition.label)
            term_counts[key] = frequency
            category_counts[category] += frequency
            term_presence.add(key)
            category_presence.add(category)

            term_rows.append(
                {
                    "Subor": filename,
                    "Kategoria": category,
                    "Termin": definition.label,
                    "Frekvencia": frequency,
                    "Pocet_slov_v_dokumente": word_count,
                    f"Na_{normalization_base}_slov": round(
                        safe_divide(frequency * normalization_base, word_count), 4
                    ),
                    "Pritomnost_0_1": 1,
                }
            )

            contexts = find_contexts(sentences, pattern, max_contexts_per_term)
            context_rows.extend(
                {
                    "Subor": filename,
                    "Kategoria": category,
                    "Termin": definition.label,
                    "Poradie_kontextu": index,
                    "Kontext": context,
                }
                for index, context in enumerate(contexts, start=1)
            )

    for category in compiled_dictionary:
        frequency = category_counts.get(category, 0)
        category_rows.append(
            {
                "Subor": filename,
                "Kategoria": category,
                "Frekvencia": frequency,
                "Pocet_slov_v_dokumente": word_count,
                f"Na_{normalization_base}_slov": round(
                    safe_divide(frequency * normalization_base, word_count), 4
                ),
                "Pritomnost_0_1": int(frequency > 0),
            }
        )

    total_hits = sum(category_counts.values())
    document_row: dict[str, Any] = {
        "Subor": filename,
        "Metoda_extrakcie": extraction_method,
        "Pocet_slov": word_count,
        "Pocet_unikatnych_terminov": len(term_presence),
        "Pocet_kategorii_pritomnych": len(category_presence),
        "Spolu_vyskytov": total_hits,
        f"Spolu_na_{normalization_base}_slov": round(
            safe_divide(total_hits * normalization_base, word_count), 4
        ),
        "Bez_zhody_0_1": int(total_hits == 0),
    }
    for category in compiled_dictionary:
        frequency = category_counts.get(category, 0)
        document_row[f"{category}_frekvencia"] = frequency
        document_row[f"{category}_na_{normalization_base}_slov"] = round(
            safe_divide(frequency * normalization_base, word_count), 4
        )
        document_row[f"{category}_pritomnost_0_1"] = int(frequency > 0)

    return DocumentAnalysis(
        document_row=document_row,
        term_rows=term_rows,
        category_rows=category_rows,
        context_rows=context_rows,
        term_counts=term_counts,
        category_counts=category_counts,
        term_presence=term_presence,
        category_presence=category_presence,
    )


def _dataframe(rows: list[dict[str, Any]], columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame.from_records(rows, columns=columns)


def _merge_metadata(frame: pd.DataFrame, metadata: pd.DataFrame | None) -> pd.DataFrame:
    if metadata is None or "Subor" not in frame.columns:
        return frame
    return frame.merge(metadata, on="Subor", how="left", validate="many_to_one")


def _build_corpus_summary(
    dictionary: TermDictionary,
    term_counts: Counter[tuple[str, str]],
    term_document_frequency: Counter[tuple[str, str]],
    category_counts: Counter[str],
    category_document_frequency: Counter[str],
    processed_documents: int,
    total_words: int,
    normalization_base: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    normalized_column = f"Na_{normalization_base}_slov_v_korpuse"

    for category, definitions in dictionary.items():
        category_frequency = category_counts.get(category, 0)
        category_doc_frequency = category_document_frequency.get(category, 0)
        rows.append(
            {
                "Typ": "Kategoria",
                "Kategoria": category,
                "Termin": "",
                "Frekvencia_v_korpuse": category_frequency,
                "Document_frequency": category_doc_frequency,
                "Podiel_dokumentov_percent": round(
                    safe_divide(category_doc_frequency * 100, processed_documents), 2
                ),
                normalized_column: round(
                    safe_divide(category_frequency * normalization_base, total_words), 4
                ),
            }
        )
        for definition in definitions:
            key = (category, definition.label)
            frequency = term_counts.get(key, 0)
            doc_frequency = term_document_frequency.get(key, 0)
            rows.append(
                {
                    "Typ": "Termin",
                    "Kategoria": category,
                    "Termin": definition.label,
                    "Frekvencia_v_korpuse": frequency,
                    "Document_frequency": doc_frequency,
                    "Podiel_dokumentov_percent": round(
                        safe_divide(doc_frequency * 100, processed_documents), 2
                    ),
                    normalized_column: round(
                        safe_divide(frequency * normalization_base, total_words), 4
                    ),
                }
            )

    total_frequency = sum(category_counts.values())
    rows.append(
        {
            "Typ": "Meta",
            "Kategoria": "",
            "Termin": "CELKOVY_KORPUS",
            "Frekvencia_v_korpuse": total_frequency,
            "Document_frequency": processed_documents,
            "Podiel_dokumentov_percent": 100.0 if processed_documents else 0.0,
            normalized_column: round(
                safe_divide(total_frequency * normalization_base, total_words), 4
            ),
        }
    )
    return pd.DataFrame.from_records(rows)


def analyze_corpus(
    config: AnalysisConfig,
    dictionary: TermDictionary = DEFAULT_DICTIONARY,
    extractor: ExtractionFunction = extract_text_from_pdf,
) -> CorpusAnalysisResult:
    """Analyze every PDF and return stable-schema data frames."""

    compiled_dictionary = compile_dictionary(dictionary)
    pdf_paths = discover_pdf_files(config.corpus_dir, config.recursive)
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in: {config.corpus_dir}")
    metadata = load_metadata(config.metadata_file)

    document_rows: list[dict[str, Any]] = []
    term_rows: list[dict[str, Any]] = []
    category_rows: list[dict[str, Any]] = []
    context_rows: list[dict[str, Any]] = []
    problematic_rows: list[dict[str, Any]] = []
    no_match_rows: list[dict[str, Any]] = []

    total_words = 0
    category_counts: Counter[str] = Counter()
    term_counts: Counter[tuple[str, str]] = Counter()
    term_document_frequency: Counter[tuple[str, str]] = Counter()
    category_document_frequency: Counter[str] = Counter()

    relative_names = tuple(path.relative_to(config.corpus_dir).as_posix() for path in pdf_paths)
    for index, (pdf_path, relative_name) in enumerate(
        zip(pdf_paths, relative_names, strict=True), start=1
    ):
        LOGGER.info("[%d/%d] %s", index, len(pdf_paths), relative_name)
        extraction = extractor(pdf_path, config.min_text_length)
        if not extraction.succeeded:
            problematic_rows.append({"Subor": relative_name, "Status": extraction.status})
            LOGGER.warning("Skipped %s: %s", relative_name, extraction.status)
            continue

        try:
            document = analyze_document(
                filename=relative_name,
                text=extraction.text,
                extraction_method=extraction.method or "unknown",
                compiled_dictionary=compiled_dictionary,
                normalization_base=config.normalization_base,
                max_contexts_per_term=config.max_contexts_per_term,
            )
        except ValueError as error:
            problematic_rows.append({"Subor": relative_name, "Status": str(error)})
            LOGGER.warning("Skipped %s: %s", relative_name, error)
            continue

        document_rows.append(document.document_row)
        term_rows.extend(document.term_rows)
        category_rows.extend(document.category_rows)
        context_rows.extend(document.context_rows)
        total_words += int(document.document_row["Pocet_slov"])
        category_counts.update(document.category_counts)
        term_counts.update(document.term_counts)
        term_document_frequency.update(document.term_presence)
        category_document_frequency.update(document.category_presence)

        if document.document_row["Bez_zhody_0_1"]:
            no_match_rows.append(
                {
                    "Subor": relative_name,
                    "Status": "Bez zhody s kľúčovými slovami",
                    "Metoda_extrakcie": extraction.method,
                    "Pocet_slov": document.document_row["Pocet_slov"],
                }
            )

    processed_documents = len(document_rows)
    normalized = config.normalization_base
    categories = list(dictionary)
    document_columns = [
        "Subor",
        "Metoda_extrakcie",
        "Pocet_slov",
        "Pocet_unikatnych_terminov",
        "Pocet_kategorii_pritomnych",
        "Spolu_vyskytov",
        f"Spolu_na_{normalized}_slov",
        "Bez_zhody_0_1",
    ]
    for category in categories:
        document_columns.extend(
            [
                f"{category}_frekvencia",
                f"{category}_na_{normalized}_slov",
                f"{category}_pritomnost_0_1",
            ]
        )

    documents = _dataframe(document_rows, document_columns)
    terms = _dataframe(
        term_rows,
        [
            "Subor",
            "Kategoria",
            "Termin",
            "Frekvencia",
            "Pocet_slov_v_dokumente",
            f"Na_{normalized}_slov",
            "Pritomnost_0_1",
        ],
    )
    categories_frame = _dataframe(
        category_rows,
        [
            "Subor",
            "Kategoria",
            "Frekvencia",
            "Pocet_slov_v_dokumente",
            f"Na_{normalized}_slov",
            "Pritomnost_0_1",
        ],
    )
    contexts = _dataframe(
        context_rows,
        ["Subor", "Kategoria", "Termin", "Poradie_kontextu", "Kontext"],
    )
    problematic = _dataframe(problematic_rows, ["Subor", "Status"])
    no_match = _dataframe(
        no_match_rows,
        ["Subor", "Status", "Metoda_extrakcie", "Pocet_slov"],
    )

    dictionary_rows = [
        {
            "Kategoria": category,
            "Termin": definition.label,
            "Rezim_zhody": definition.match_mode,
        }
        for category, definitions in dictionary.items()
        for definition in definitions
    ]
    dictionary_frame = pd.DataFrame.from_records(dictionary_rows)
    corpus_summary = _build_corpus_summary(
        dictionary=dictionary,
        term_counts=term_counts,
        term_document_frequency=term_document_frequency,
        category_counts=category_counts,
        category_document_frequency=category_document_frequency,
        processed_documents=processed_documents,
        total_words=total_words,
        normalization_base=normalized,
    )

    return CorpusAnalysisResult(
        pdf_files=relative_names,
        processed_documents=processed_documents,
        total_words=total_words,
        category_counts=category_counts,
        documents=_merge_metadata(documents, metadata),
        terms_by_document=_merge_metadata(terms, metadata),
        categories_by_document=_merge_metadata(categories_frame, metadata),
        contexts=_merge_metadata(contexts, metadata),
        corpus_summary=corpus_summary,
        problematic_files=_merge_metadata(problematic, metadata),
        no_match_files=_merge_metadata(no_match, metadata),
        dictionary=dictionary_frame,
    )

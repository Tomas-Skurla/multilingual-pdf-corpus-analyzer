"""Deterministic CSV, Excel, and text-report output."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from corpus_analysis.models import AnalysisConfig, CorpusAnalysisResult

HEADER_FILL = PatternFill(fill_type="solid", fgColor="D9EAF7")


@contextmanager
def _atomic_destination(destination: Path) -> Iterator[Path]:
    """Write beside the target and replace it only after a successful export."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}.", suffix=destination.suffix, dir=destination.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        yield temporary_path
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def _write_excel(frame: pd.DataFrame, destination: Path) -> None:
    with (
        _atomic_destination(destination) as temporary_path,
        pd.ExcelWriter(temporary_path, engine="openpyxl") as writer,
    ):
        frame.to_excel(writer, index=False, sheet_name="data")
        worksheet = writer.sheets["data"]
        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions

        for cell in worksheet[1]:
            cell.font = Font(bold=True)
            cell.fill = HEADER_FILL
            cell.alignment = Alignment(vertical="top")

        for column_index, column_name in enumerate(frame.columns, start=1):
            sample = frame[column_name].head(500).dropna().astype(str)
            max_length = max([len(str(column_name)), *(len(value) for value in sample)])
            worksheet.column_dimensions[get_column_letter(column_index)].width = min(
                max_length + 2, 60
            )


def _write_csv(frame: pd.DataFrame, destination: Path) -> None:
    with _atomic_destination(destination) as temporary_path:
        frame.to_csv(temporary_path, index=False, sep=";", encoding="utf-8-sig")


def _write_text(content: str, destination: Path) -> None:
    with _atomic_destination(destination) as temporary_path:
        temporary_path.write_text(content, encoding="utf-8")


def build_text_report(result: CorpusAnalysisResult, normalization_base: int) -> str:
    """Build the human-readable Slovak summary shipped with tabular data."""

    lines = [
        "=" * 70,
        "REPORT Z OBSAHOVEJ ANALÝZY KORPUSU",
        "=" * 70,
        f"Všetky nájdené PDF: {len(result.pdf_files)}",
        f"Úspešne spracované dokumenty: {result.processed_documents}",
        f"Problematické dokumenty: {len(result.problematic_files)}",
        f"Dokumenty bez zhody: {len(result.no_match_files)}",
        f"Počet slov v korpuse: {result.total_words}",
    ]

    for category, frequency in result.category_counts.items():
        lines.append(f"Celkový počet výskytov {category}: {frequency}")

    total_frequency = sum(result.category_counts.values())
    lines.extend([f"Celkový počet výskytov spolu: {total_frequency}", ""])
    if result.total_words:
        relative_frequency = total_frequency * normalization_base / result.total_words
        lines.extend(
            [
                f"Relatívna frekvencia spolu na {normalization_base} slov: "
                f"{relative_frequency:.4f}",
                "",
            ]
        )

    category_rows = result.corpus_summary.loc[result.corpus_summary["Typ"] == "Kategoria"]
    if not category_rows.empty:
        lines.extend(["-" * 70, "KATEGÓRIE V KORPUSE", "-" * 70])
        normalized_column = f"Na_{normalization_base}_slov_v_korpuse"
        for row in category_rows.to_dict(orient="records"):
            lines.append(
                f"{row['Kategoria']}: frekvencia={row['Frekvencia_v_korpuse']}, "
                f"document_frequency={row['Document_frequency']}, "
                f"podiel_dokumentov={row['Podiel_dokumentov_percent']} %, "
                f"na_{normalization_base}_slov={row[normalized_column]}"
            )
        lines.append("")

    term_rows = result.corpus_summary.loc[result.corpus_summary["Typ"] == "Termin"]
    term_rows = term_rows.sort_values(
        by=["Frekvencia_v_korpuse", "Document_frequency", "Termin"],
        ascending=[False, False, True],
    ).head(10)
    if not term_rows.empty:
        lines.extend(["-" * 70, "TOP 10 TERMÍNOV V KORPUSE", "-" * 70])
        for row in term_rows.to_dict(orient="records"):
            lines.append(
                f"{row['Kategoria']} | {row['Termin']} | "
                f"frekvencia={row['Frekvencia_v_korpuse']} | "
                f"document_frequency={row['Document_frequency']} | "
                f"podiel_dokumentov={row['Podiel_dokumentov_percent']} %"
            )
        lines.append("")

    if not result.documents.empty:
        total_relative_column = f"Spolu_na_{normalization_base}_slov"
        top_documents = result.documents.sort_values(
            by=[total_relative_column, "Spolu_vyskytov"], ascending=[False, False]
        ).head(10)
        lines.extend(
            [
                "-" * 70,
                "TOP 10 DOKUMENTOV PODĽA CELKOVEJ RELATÍVNEJ FREKVENCIE",
                "-" * 70,
            ]
        )
        for row in top_documents.to_dict(orient="records"):
            lines.append(
                f"{row['Subor']} | spolu={row['Spolu_vyskytov']} | "
                f"na_{normalization_base}_slov={row[total_relative_column]} | "
                f"pocet_slov={row['Pocet_slov']}"
            )
        lines.append("")

    if not result.no_match_files.empty:
        lines.extend(["-" * 70, "DOKUMENTY BEZ ZHODY S KĽÚČOVÝMI SLOVAMI", "-" * 70])
        for row in result.no_match_files.to_dict(orient="records"):
            lines.append(
                f"{row['Subor']} | počet_slov={row['Pocet_slov']} | "
                f"metóda={row['Metoda_extrakcie']}"
            )
        lines.append("")

    if not result.problematic_files.empty:
        lines.extend(["-" * 70, "PROBLEMATICKÉ DOKUMENTY", "-" * 70])
        for row in result.problematic_files.to_dict(orient="records"):
            lines.append(f"{row['Subor']} | {row['Status']}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_outputs(result: CorpusAnalysisResult, config: AnalysisConfig) -> tuple[Path, ...]:
    """Persist every result and return the created paths in display order."""

    datasets = (
        ("01_documents", result.documents),
        ("02_corpus_summary", result.corpus_summary),
        ("03_dictionary", result.dictionary),
        ("05_terms_by_document", result.terms_by_document),
        ("06_categories_by_document", result.categories_by_document),
        ("07_contexts", result.contexts),
        ("08_problematic_files", result.problematic_files),
        ("09_no_match_files", result.no_match_files),
    )
    created: list[Path] = []
    for base_name, frame in datasets:
        excel_path = config.output_dir / f"{base_name}.xlsx"
        _write_excel(frame, excel_path)
        created.append(excel_path)
        if config.export_csv:
            csv_path = config.output_dir / f"{base_name}.csv"
            _write_csv(frame, csv_path)
            created.append(csv_path)

    report_path = config.output_dir / "04_report.txt"
    _write_text(build_text_report(result, config.normalization_base), report_path)
    created.insert(6 if config.export_csv else 3, report_path)
    return tuple(created)

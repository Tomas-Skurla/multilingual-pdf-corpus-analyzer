"""Command-line entry point for corpus analysis."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from corpus_analysis.analysis import analyze_corpus
from corpus_analysis.models import AnalysisConfig
from corpus_analysis.reporting import write_outputs


def build_analysis_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="corpus-analyze",
        description="Analyze multilingual keyword frequencies in a PDF corpus.",
    )
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=Path("Analyza_Korpus"),
        help="Directory containing PDF files (default: %(default)s)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Vystupy_DP"),
        help="Destination for reports (default: %(default)s)",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        help="Optional CSV metadata file with a unique 'Subor' column",
    )
    parser.add_argument(
        "--recursive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include PDFs in nested directories (default: enabled)",
    )
    parser.add_argument(
        "--min-text-length",
        type=int,
        default=80,
        help="Minimum normalized characters accepted from an extractor",
    )
    parser.add_argument(
        "--normalization-base",
        type=int,
        default=10_000,
        help="Denominator used for relative frequencies (default: %(default)s)",
    )
    parser.add_argument(
        "--max-contexts",
        type=int,
        default=5,
        help="Maximum saved contexts per term and document (default: %(default)s)",
    )
    parser.add_argument("--no-csv", action="store_true", help="Write XLSX only")
    parser.add_argument("--verbose", action="store_true", help="Enable detailed logs")
    return parser


def analysis_main(argv: Sequence[str] | None = None) -> int:
    parser = build_analysis_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    try:
        config = AnalysisConfig(
            corpus_dir=args.corpus_dir,
            output_dir=args.output_dir,
            metadata_file=args.metadata,
            min_text_length=args.min_text_length,
            normalization_base=args.normalization_base,
            max_contexts_per_term=args.max_contexts,
            recursive=args.recursive,
            export_csv=not args.no_csv,
        )
        result = analyze_corpus(config)
        created = write_outputs(result, config)
    except (OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")

    print(
        f"Processed {result.processed_documents}/{len(result.pdf_files)} documents; "
        f"{result.total_words} words; {sum(result.category_counts.values())} matches."
    )
    print("Created outputs:")
    for output_path in created:
        print(f" - {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(analysis_main())

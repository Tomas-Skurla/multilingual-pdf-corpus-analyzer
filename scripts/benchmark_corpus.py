"""Measure end-to-end analysis wall time and Python peak allocations."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import tempfile
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from corpus_analysis.analysis import analyze_corpus  # noqa: E402
from corpus_analysis.models import AnalysisConfig  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--min-text-length", type=int, default=80)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 100:
        parser.error("--repeats must be between 1 and 100")

    timings: list[float] = []
    peaks: list[int] = []
    processed_documents = 0
    total_words = 0
    pdf_files = 0
    with tempfile.TemporaryDirectory() as temporary_directory:
        config = AnalysisConfig(
            corpus_dir=args.corpus_dir,
            output_dir=Path(temporary_directory),
            min_text_length=args.min_text_length,
        )
        for repeat in range(1, args.repeats + 1):
            tracemalloc.start()
            started = perf_counter()
            result = analyze_corpus(config)
            elapsed = perf_counter() - started
            _current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            timings.append(elapsed)
            peaks.append(peak)
            processed_documents = result.processed_documents
            total_words = result.total_words
            pdf_files = len(result.pdf_files)
            print(
                f"repeat {repeat}/{args.repeats}: {elapsed:.3f}s, peak={peak / 1_048_576:.2f} MiB"
            )

    payload = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpus_dir": str(args.corpus_dir.resolve()),
        "pdf_files": pdf_files,
        "processed_documents": processed_documents,
        "total_words": total_words,
        "repeats": args.repeats,
        "seconds": timings,
        "mean_seconds": statistics.fmean(timings),
        "median_seconds": statistics.median(timings),
        "peak_python_bytes": peaks,
        "maximum_peak_python_bytes": max(peaks),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{args.output.name}.", dir=args.output.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
        temporary_path.replace(args.output)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"benchmark: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

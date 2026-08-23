"""Backward-compatible launcher for the corpus analysis CLI."""

from corpus_analysis.cli import analysis_main

if __name__ == "__main__":
    raise SystemExit(analysis_main())

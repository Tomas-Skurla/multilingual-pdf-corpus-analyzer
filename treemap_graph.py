"""Backward-compatible launcher for the data-driven treemap CLI."""

from corpus_analysis.treemap import main

if __name__ == "__main__":
    raise SystemExit(main())

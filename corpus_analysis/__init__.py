"""Tools for reproducible keyword analysis of PDF corpora."""

from corpus_analysis.analysis import analyze_corpus
from corpus_analysis.models import AnalysisConfig, CorpusAnalysisResult

__all__ = ["AnalysisConfig", "CorpusAnalysisResult", "analyze_corpus"]
__version__ = "1.1.0"

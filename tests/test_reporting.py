from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

import pandas as pd

from corpus_analysis.models import CorpusAnalysisResult
from corpus_analysis.reporting import _atomic_destination, build_text_report


class ReportingTests(unittest.TestCase):
    def test_atomic_destination_replaces_only_after_success(self) -> None:
        with tempfile.TemporaryDirectory(dir=".") as temporary_directory:
            destination = Path(temporary_directory) / "report.txt"
            destination.write_text("original", encoding="utf-8")

            with (
                self.assertRaises(RuntimeError),
                _atomic_destination(destination) as temporary_path,
            ):
                temporary_path.write_text("incomplete", encoding="utf-8")
                raise RuntimeError("simulated export failure")

            self.assertEqual(destination.read_text(encoding="utf-8"), "original")
            self.assertEqual(list(destination.parent.iterdir()), [destination])

            with _atomic_destination(destination) as temporary_path:
                temporary_path.write_text("complete", encoding="utf-8")

            self.assertEqual(destination.read_text(encoding="utf-8"), "complete")

    def test_text_report_lists_successful_documents_without_matches(self) -> None:
        empty = pd.DataFrame()
        result = CorpusAnalysisResult(
            pdf_files=("none.pdf",),
            processed_documents=1,
            total_words=2,
            category_counts=Counter(),
            documents=empty,
            terms_by_document=empty,
            categories_by_document=empty,
            contexts=empty,
            corpus_summary=pd.DataFrame(
                columns=[
                    "Typ",
                    "Kategoria",
                    "Termin",
                    "Frekvencia_v_korpuse",
                    "Document_frequency",
                    "Podiel_dokumentov_percent",
                    "Na_10000_slov_v_korpuse",
                ]
            ),
            problematic_files=empty,
            no_match_files=pd.DataFrame(
                [
                    {
                        "Subor": "none.pdf",
                        "Pocet_slov": 2,
                        "Metoda_extrakcie": "test",
                    }
                ]
            ),
            dictionary=empty,
        )

        report = build_text_report(result, 10_000)

        self.assertIn("DOKUMENTY BEZ ZHODY", report)
        self.assertIn("none.pdf | počet_slov=2 | metóda=test", report)


if __name__ == "__main__":
    unittest.main()

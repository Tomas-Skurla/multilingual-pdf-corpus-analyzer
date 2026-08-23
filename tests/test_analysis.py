from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from corpus_analysis.analysis import (
    analyze_corpus,
    analyze_document,
    discover_pdf_files,
    load_metadata,
)
from corpus_analysis.dictionary import exact, prefix
from corpus_analysis.models import AnalysisConfig, ExtractionResult
from corpus_analysis.reporting import write_outputs
from corpus_analysis.text_processing import compile_dictionary, normalize_text

TEST_DICTIONARY = {
    "technical": (
        exact("gdp"),
        prefix("incident response"),
        exact("incident"),
    ),
    "economic": (exact("supply chain"),),
}


class DocumentAnalysisTests(unittest.TestCase):
    def test_counts_terms_categories_and_independent_nested_entries(self) -> None:
        document = analyze_document(
            filename="sample.pdf",
            text=normalize_text(
                "GDP, not GDPR. Incident response followed an incident. Supply chain."
            ),
            extraction_method="test",
            compiled_dictionary=compile_dictionary(TEST_DICTIONARY),
            normalization_base=10_000,
            max_contexts_per_term=2,
        )

        counts = {row["Termin"]: row["Frekvencia"] for row in document.term_rows}
        self.assertEqual(
            counts,
            {"gdp": 1, "incident response": 1, "incident": 2, "supply chain": 1},
        )
        self.assertEqual(document.document_row["Spolu_vyskytov"], 5)
        self.assertEqual(document.document_row["Pocet_kategorii_pritomnych"], 2)
        self.assertEqual(len(document.context_rows), 4)

    def test_document_without_matches_has_stable_category_rows(self) -> None:
        document = analyze_document(
            filename="none.pdf",
            text="ordinary words only",
            extraction_method="test",
            compiled_dictionary=compile_dictionary(TEST_DICTIONARY),
            normalization_base=1_000,
            max_contexts_per_term=2,
        )
        self.assertEqual(document.term_rows, [])
        self.assertEqual(len(document.category_rows), 2)
        self.assertEqual(document.document_row["Bez_zhody_0_1"], 1)

    def test_document_rejects_text_without_countable_words(self) -> None:
        with self.assertRaisesRegex(ValueError, "countable word"):
            analyze_document(
                filename="empty.pdf",
                text="---",
                extraction_method="test",
                compiled_dictionary=compile_dictionary(TEST_DICTIONARY),
                normalization_base=1_000,
                max_contexts_per_term=2,
            )


class CorpusAnalysisTests(unittest.TestCase):
    def test_discovers_pdf_files_deterministically_and_recursively(self) -> None:
        with tempfile.TemporaryDirectory(dir=".") as temporary_directory:
            root = Path(temporary_directory)
            (root / "nested").mkdir()
            (root / "B.PDF").touch()
            (root / "a.pdf").touch()
            (root / "nested" / "c.pdf").touch()
            self.assertEqual(len(discover_pdf_files(root)), 3)
            self.assertEqual(
                [path.name for path in discover_pdf_files(root, recursive=False)],
                ["a.pdf", "B.PDF"],
            )

    def test_duplicate_metadata_fails_fast(self) -> None:
        with tempfile.TemporaryDirectory(dir=".") as temporary_directory:
            metadata_path = Path(temporary_directory) / "metadata.csv"
            metadata_path.write_text("Subor;Year\na.pdf;2024\na.pdf;2025\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_metadata(metadata_path)

    def test_metadata_reports_missing_file_and_required_column(self) -> None:
        with tempfile.TemporaryDirectory(dir=".") as temporary_directory:
            root = Path(temporary_directory)
            with self.assertRaisesRegex(FileNotFoundError, "does not exist"):
                load_metadata(root / "missing.csv")

            metadata_path = root / "metadata.csv"
            metadata_path.write_text("Year\n2025\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Subor"):
                load_metadata(metadata_path)

    def test_empty_corpus_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(dir=".") as temporary_directory:
            root = Path(temporary_directory)
            with self.assertRaisesRegex(FileNotFoundError, "No PDF"):
                analyze_corpus(AnalysisConfig(root, root / "output"), TEST_DICTIONARY)

    def test_zero_word_document_is_recorded_as_problematic(self) -> None:
        with tempfile.TemporaryDirectory(dir=".") as temporary_directory:
            root = Path(temporary_directory)
            (root / "empty.pdf").touch()
            result = analyze_corpus(
                AnalysisConfig(root, root / "output"),
                TEST_DICTIONARY,
                lambda _path, _minimum: ExtractionResult("---", "test"),
            )

            self.assertEqual(result.processed_documents, 0)
            self.assertEqual(len(result.problematic_files), 1)
            self.assertIn("countable word", result.problematic_files.iloc[0]["Status"])

    def test_successful_document_without_matches_is_reported(self) -> None:
        with tempfile.TemporaryDirectory(dir=".") as temporary_directory:
            root = Path(temporary_directory)
            (root / "none.pdf").touch()
            result = analyze_corpus(
                AnalysisConfig(root, root / "output"),
                TEST_DICTIONARY,
                lambda _path, _minimum: ExtractionResult("ordinary words", "test"),
            )

            self.assertEqual(result.processed_documents, 1)
            self.assertEqual(result.no_match_files.iloc[0]["Subor"], "none.pdf")
            self.assertEqual(result.no_match_files.iloc[0]["Metoda_extrakcie"], "test")

    def test_document_frequency_counts_a_term_once_per_document(self) -> None:
        with tempfile.TemporaryDirectory(dir=".") as temporary_directory:
            corpus = Path(temporary_directory) / "corpus"
            corpus.mkdir()
            (corpus / "one.pdf").touch()
            (corpus / "two.pdf").touch()

            def fake_extractor(path: Path, _: int) -> ExtractionResult:
                text = "gdp gdp" if path.name == "one.pdf" else "gdp"
                return ExtractionResult(text, "test")

            result = analyze_corpus(
                AnalysisConfig(corpus_dir=corpus, output_dir=corpus.parent / "output"),
                {"economic": (exact("gdp"),)},
                fake_extractor,
            )
            term = result.corpus_summary.loc[
                (result.corpus_summary["Typ"] == "Termin")
                & (result.corpus_summary["Termin"] == "gdp")
            ].iloc[0]
            category = result.corpus_summary.loc[result.corpus_summary["Typ"] == "Kategoria"].iloc[
                0
            ]

            self.assertEqual(term["Frekvencia_v_korpuse"], 3)
            self.assertEqual(term["Document_frequency"], 2)
            self.assertEqual(category["Document_frequency"], 2)
            self.assertEqual(term["Podiel_dokumentov_percent"], 100.0)

    def test_metadata_joins_on_recursive_relative_paths(self) -> None:
        with tempfile.TemporaryDirectory(dir=".") as temporary_directory:
            root = Path(temporary_directory)
            corpus = root / "corpus"
            (corpus / "first").mkdir(parents=True)
            (corpus / "second").mkdir()
            (corpus / "first" / "report.pdf").touch()
            (corpus / "second" / "report.pdf").touch()
            metadata = root / "metadata.csv"
            metadata.write_text(
                "Subor;Year\nfirst/report.pdf;2024\nsecond/report.pdf;2025\n",
                encoding="utf-8",
            )

            result = analyze_corpus(
                AnalysisConfig(
                    corpus_dir=corpus,
                    output_dir=root / "output",
                    metadata_file=metadata,
                    recursive=True,
                ),
                {"economic": (exact("gdp"),)},
                lambda _path, _minimum: ExtractionResult("gdp", "test"),
            )

            years = dict(zip(result.documents["Subor"], result.documents["Year"], strict=True))
            self.assertEqual(
                years,
                {"first/report.pdf": 2024, "second/report.pdf": 2025},
            )
            self.assertEqual(len(result.documents), 2)

    def test_pipeline_continues_after_a_problematic_pdf_and_writes_outputs(self) -> None:
        with tempfile.TemporaryDirectory(dir=".") as temporary_directory:
            root = Path(temporary_directory)
            corpus = root / "corpus"
            output = root / "output"
            corpus.mkdir()
            (corpus / "good.pdf").touch()
            (corpus / "broken.pdf").touch()

            def fake_extractor(path: Path, _: int) -> ExtractionResult:
                if path.name == "broken.pdf":
                    return ExtractionResult("", None, ("test: corrupt",))
                return ExtractionResult(normalize_text("GDP and supply chain."), "test")

            config = AnalysisConfig(
                corpus_dir=corpus,
                output_dir=output,
                min_text_length=1,
                export_csv=True,
            )
            result = analyze_corpus(config, TEST_DICTIONARY, fake_extractor)
            self.assertEqual(result.processed_documents, 1)
            self.assertEqual(len(result.problematic_files), 1)
            self.assertEqual(
                list(result.terms_by_document.columns[:3]),
                ["Subor", "Kategoria", "Termin"],
            )

            outputs = write_outputs(result, config)
            self.assertTrue(all(path.is_file() for path in outputs))
            self.assertIn(output / "04_report.txt", outputs)
            report = (output / "04_report.txt").read_text(encoding="utf-8")
            self.assertIn("Úspešne spracované dokumenty: 1", report)
            self.assertIn("Problematické dokumenty: 1", report)


if __name__ == "__main__":
    unittest.main()

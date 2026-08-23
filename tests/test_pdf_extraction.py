from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from corpus_analysis.pdf_extraction import (
    extract_text_from_pdf,
    extract_with_pdfplumber,
    extract_with_pypdf,
)


class PdfExtractionTests(unittest.TestCase):
    def test_pdfplumber_adapter_joins_non_empty_pages(self) -> None:
        first_page = MagicMock()
        first_page.extract_text.return_value = "First page"
        empty_page = MagicMock()
        empty_page.extract_text.return_value = None
        opened_pdf = MagicMock()
        opened_pdf.__enter__.return_value = SimpleNamespace(pages=[first_page, empty_page])

        with patch("corpus_analysis.pdf_extraction.pdfplumber.open", return_value=opened_pdf):
            text = extract_with_pdfplumber(Path("unused.pdf"))

        self.assertEqual(text, "First page")

    def test_pypdf_adapter_joins_non_empty_pages(self) -> None:
        first_page = MagicMock()
        first_page.extract_text.return_value = "First page"
        empty_page = MagicMock()
        empty_page.extract_text.return_value = ""
        reader = SimpleNamespace(pages=[first_page, empty_page])

        with tempfile.TemporaryDirectory(dir=".") as temporary_directory:
            pdf_path = Path(temporary_directory) / "sample.pdf"
            pdf_path.write_bytes(b"placeholder")
            with patch("corpus_analysis.pdf_extraction.PdfReader", return_value=reader):
                text = extract_with_pypdf(pdf_path)

        self.assertEqual(text, "First page")

    def test_falls_back_after_an_extractor_error(self) -> None:
        def broken(_: Path) -> str:
            raise RuntimeError("broken parser")

        def working(_: Path) -> str:
            return "Enough extracted text"

        result = extract_text_from_pdf(
            Path("unused.pdf"),
            min_text_length=5,
            extractors=(("broken", broken), ("working", working)),
        )
        self.assertTrue(result.succeeded)
        self.assertEqual(result.method, "working")
        self.assertIn("broken parser", result.errors[0])

    def test_reports_short_text_from_all_extractors(self) -> None:
        result = extract_text_from_pdf(
            Path("unused.pdf"),
            min_text_length=10,
            extractors=(("short", lambda _: "tiny"),),
        )
        self.assertFalse(result.succeeded)
        self.assertIn("only 4 normalized characters", result.status)

    def test_rejects_an_empty_extractor_chain(self) -> None:
        with self.assertRaisesRegex(ValueError, "At least one"):
            extract_text_from_pdf(Path("unused.pdf"), extractors=())

    def test_rejects_invalid_minimum_text_length(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 1"):
            extract_text_from_pdf(Path("unused.pdf"), min_text_length=0)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import io
import runpy
import sys
import tempfile
import unittest
import warnings
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from corpus_analysis.cli import analysis_main, build_analysis_parser
from corpus_analysis.dictionary import CONCEPT_TERMS
from corpus_analysis.treemap import main as treemap_main


class CliTests(unittest.TestCase):
    def test_analysis_cli_recurses_by_default_and_allows_opt_out(self) -> None:
        parser = build_analysis_parser()

        self.assertTrue(parser.parse_args([]).recursive)
        self.assertFalse(parser.parse_args(["--no-recursive"]).recursive)

    def test_analysis_cli_reports_a_missing_corpus(self) -> None:
        with tempfile.TemporaryDirectory(dir=".") as temporary_directory:
            root = Path(temporary_directory)
            standard_error = io.StringIO()
            with redirect_stderr(standard_error), self.assertRaises(SystemExit) as raised:
                analysis_main(
                    [
                        "--corpus-dir",
                        str(root / "missing"),
                        "--output-dir",
                        str(root / "output"),
                    ]
                )

            self.assertEqual(raised.exception.code, 2)
            self.assertIn("Corpus directory does not exist", standard_error.getvalue())

    def test_analysis_cli_reports_success_and_created_outputs(self) -> None:
        result = SimpleNamespace(
            processed_documents=2,
            pdf_files=("first.pdf", "second.pdf"),
            total_words=42,
            category_counts=Counter({"economic": 3}),
        )
        created_path = Path("output") / "01_documents.xlsx"
        created = (created_path,)
        standard_output = io.StringIO()
        with (
            patch("corpus_analysis.cli.analyze_corpus", return_value=result) as analyze,
            patch("corpus_analysis.cli.write_outputs", return_value=created),
            redirect_stdout(standard_output),
        ):
            exit_code = analysis_main(
                ["--corpus-dir", "corpus", "--output-dir", "output", "--no-csv"]
            )

        self.assertEqual(exit_code, 0)
        self.assertFalse(analyze.call_args.args[0].export_csv)
        self.assertIn("Processed 2/2 documents; 42 words; 3 matches", standard_output.getvalue())
        self.assertIn(str(created_path), standard_output.getvalue())

    def test_treemap_cli_creates_svg_and_png_from_semicolon_csv(self) -> None:
        with tempfile.TemporaryDirectory(dir=".") as temporary_directory:
            root = Path(temporary_directory)
            summary_path = root / "summary.csv"
            output_prefix = root / "rendered" / "concepts"
            rows = [
                {
                    "Typ": "Termin",
                    "Termin": configured_terms[0],
                    "Frekvencia_v_korpuse": index,
                }
                for index, configured_terms in enumerate(CONCEPT_TERMS.values(), start=1)
            ]
            pd.DataFrame(rows).to_csv(summary_path, index=False, sep=";")

            standard_output = io.StringIO()
            with redirect_stdout(standard_output):
                exit_code = treemap_main(
                    [
                        "--summary",
                        str(summary_path),
                        "--output-prefix",
                        str(output_prefix),
                        "--dpi",
                        "20",
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertGreater(output_prefix.with_suffix(".svg").stat().st_size, 0)
            self.assertGreater(output_prefix.with_suffix(".png").stat().st_size, 0)
            self.assertIn("Saved SVG", standard_output.getvalue())

    def test_module_entry_points_exit_cleanly_on_missing_inputs(self) -> None:
        modules_and_arguments = (
            ("corpus_analysis.cli", ["corpus-analyze", "--corpus-dir", "missing"]),
            ("corpus_analysis.treemap", ["corpus-treemap", "--summary", "missing.xlsx"]),
        )
        for module_name, arguments in modules_and_arguments:
            with (
                self.subTest(module=module_name),
                patch.object(sys, "argv", arguments),
                warnings.catch_warnings(),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as raised,
            ):
                warnings.simplefilter("ignore", RuntimeWarning)
                runpy.run_module(module_name, run_name="__main__")
            self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()

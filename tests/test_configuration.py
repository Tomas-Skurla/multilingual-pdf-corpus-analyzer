from __future__ import annotations

import unittest
from pathlib import Path

from corpus_analysis.dictionary import TermDefinition, TermDictionary, exact, inflected
from corpus_analysis.models import AnalysisConfig, ExtractionResult
from corpus_analysis.text_processing import compile_dictionary


class ConfigurationTests(unittest.TestCase):
    def test_analysis_config_recurses_by_default(self) -> None:
        self.assertTrue(AnalysisConfig(Path("corpus"), Path("output")).recursive)

    def test_analysis_config_rejects_invalid_minimum_text_length(self) -> None:
        with self.assertRaisesRegex(ValueError, "min_text_length"):
            AnalysisConfig(Path("corpus"), Path("output"), min_text_length=0)

    def test_analysis_config_rejects_invalid_normalization_base(self) -> None:
        with self.assertRaisesRegex(ValueError, "normalization_base"):
            AnalysisConfig(Path("corpus"), Path("output"), normalization_base=0)

    def test_analysis_config_rejects_invalid_context_limit(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_contexts_per_term"):
            AnalysisConfig(Path("corpus"), Path("output"), max_contexts_per_term=-1)

    def test_term_definition_rejects_blank_label(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot be blank"):
            TermDefinition("   ")

    def test_term_definition_rejects_prefix_with_suffixes(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot combine"):
            TermDefinition("incident", prefix=True, suffixes=("s",))

    def test_term_definition_rejects_duplicate_suffixes(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicates"):
            TermDefinition("incident", suffixes=("s", "s"))

    def test_term_definition_rejects_blank_suffix(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot be blank"):
            TermDefinition("incident", suffixes=("",))

    def test_dictionary_rejects_case_insensitive_duplicate_terms(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate terms"):
            compile_dictionary({"economic": (exact("GDP"), exact(" gdp "))})

    def test_inflected_term_describes_its_match_mode(self) -> None:
        self.assertEqual(inflected("incident", "s", "es").match_mode, "exact + s/es")

    def test_dictionary_rejects_invalid_category_shapes(self) -> None:
        invalid_dictionaries: tuple[tuple[TermDictionary, str], ...] = (
            ({}, "at least one category"),
            ({" ": (exact("gdp"),)}, "Category names"),
            ({"economic": ()}, "does not contain any terms"),
        )
        for dictionary, expected_message in invalid_dictionaries:
            with (
                self.subTest(dictionary=dictionary),
                self.assertRaisesRegex(ValueError, expected_message),
            ):
                compile_dictionary(dictionary)

    def test_successful_extraction_has_ok_status(self) -> None:
        result = ExtractionResult("text", "test")
        self.assertTrue(result.succeeded)
        self.assertEqual(result.status, "OK")


if __name__ == "__main__":
    unittest.main()

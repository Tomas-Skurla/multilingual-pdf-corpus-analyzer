from __future__ import annotations

import unittest

from corpus_analysis.dictionary import exact, inflected, prefix
from corpus_analysis.text_processing import (
    build_pattern,
    count_words,
    find_contexts,
    normalize_text,
    split_sentences,
)


class TextProcessingTests(unittest.TestCase):
    def test_normalize_text_dehyphenates_pdf_line_wraps(self) -> None:
        source = "CYBER-\nSECURITY\t  Résilience\u00ad  "
        self.assertEqual(normalize_text(source), "cybersecurity résilience")

    def test_count_words_supports_hyphens_and_apostrophes(self) -> None:
        self.assertEqual(count_words("risk-management l'état 2026"), 3)

    def test_exact_rule_does_not_match_a_longer_word(self) -> None:
        pattern = build_pattern(exact("gdp"))
        self.assertEqual(
            [match.group() for match in pattern.finditer("GDP gdpr gdp")],
            ["GDP", "gdp"],
        )

    def test_prefix_rule_matches_intentional_stems(self) -> None:
        pattern = build_pattern(prefix("vulnerabilit"))
        matches = [match.group() for match in pattern.finditer("vulnerability vulnerabilities")]
        self.assertEqual(matches, ["vulnerability", "vulnerabilities"])

    def test_inflected_rule_allows_only_configured_suffixes(self) -> None:
        pattern = build_pattern(inflected("incident", "s"))
        matches = [
            match.group()
            for match in pattern.finditer("incident incidents incidental incidentally")
        ]
        self.assertEqual(matches, ["incident", "incidents"])

    def test_multiword_rule_accepts_normalized_whitespace(self) -> None:
        pattern = build_pattern(prefix("incident response"))
        self.assertIsNotNone(pattern.search("an incident   responses plan"))

    def test_sentence_splitting_and_context_limit(self) -> None:
        sentences = split_sentences("first incident. no match! second incident; third incident")
        contexts = find_contexts(sentences, build_pattern(exact("incident")), 2)
        self.assertEqual(contexts, ["first incident.", "second incident;"])

    def test_zero_context_limit_short_circuits(self) -> None:
        self.assertEqual(find_contexts(["incident"], build_pattern(exact("incident")), 0), [])


if __name__ == "__main__":
    unittest.main()

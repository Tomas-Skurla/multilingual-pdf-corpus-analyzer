"""Pure text-normalization and keyword-matching helpers."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

from corpus_analysis.dictionary import TermDefinition, TermDictionary, validate_dictionary

WORD_PATTERN = re.compile(r"[^\W_]+(?:[’'-][^\W_]+)*", flags=re.UNICODE)
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?:;])\s+")


def normalize_text(text: str) -> str:
    """Normalize extracted PDF text without removing meaningful punctuation."""

    normalized = unicodedata.normalize("NFC", text).replace("\u00ad", "")
    # Join words split by a hyphen at a PDF line break, then flatten whitespace.
    normalized = re.sub(r"(?<=\w)-[ \t]*\r?\n[ \t]*(?=\w)", "", normalized)
    normalized = re.sub(r"[\r\n\t]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.casefold().strip()


def count_words(text: str) -> int:
    return sum(1 for _ in WORD_PATTERN.finditer(text))


def split_sentences(text: str) -> list[str]:
    return [sentence.strip() for sentence in SENTENCE_BOUNDARY.split(text) if sentence.strip()]


def build_pattern(definition: TermDefinition) -> re.Pattern[str]:
    """Build a Unicode-aware exact or explicit-prefix regex."""

    tokens = definition.label.casefold().strip().split()
    body = r"\s+".join(re.escape(token) for token in tokens)
    if definition.prefix:
        body += r"[\w-]*"
    elif definition.suffixes:
        suffixes = "|".join(
            re.escape(suffix) for suffix in sorted(definition.suffixes, key=len, reverse=True)
        )
        body += rf"(?:{suffixes})?"
    return re.compile(rf"(?<!\w){body}(?!\w)", flags=re.IGNORECASE | re.UNICODE)


def compile_dictionary(
    dictionary: TermDictionary,
) -> dict[str, tuple[tuple[TermDefinition, re.Pattern[str]], ...]]:
    validate_dictionary(dictionary)
    return {
        category: tuple((definition, build_pattern(definition)) for definition in definitions)
        for category, definitions in dictionary.items()
    }


def find_contexts(sentences: Iterable[str], pattern: re.Pattern[str], max_items: int) -> list[str]:
    if max_items <= 0:
        return []

    contexts: list[str] = []
    for sentence in sentences:
        if pattern.search(sentence):
            contexts.append(sentence)
            if len(contexts) == max_items:
                break
    return contexts

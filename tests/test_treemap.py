from __future__ import annotations

import math
import tempfile
import unittest
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import corpus_analysis.treemap as treemap_module
from corpus_analysis.dictionary import CONCEPT_TERMS
from corpus_analysis.treemap import (
    DEFAULT_STYLE,
    TreemapStyle,
    _fit_text,
    _split_vertical,
    _wrap_label,
    aggregate_concept_values,
    build_layout,
    layout_weight,
    read_corpus_summary,
    relative_luminance,
    validate_input,
)

LEGACY_VALUES = {
    "Incident": 4111,
    "Kybernetická bezpečnosť": 3929,
    "Odolnosť": 3657,
    "Zraniteľnosť": 2621,
    "Narušenie": 2101,
    "Dodávateľský reťazec": 1899,
    "Ransomware": 1555,
    "Riadenie rizík": 1201,
    "Phishing": 755,
    "Malware": 748,
    "Zmierňovanie / mitigácia": 672,
    "HDP": 604,
    "DDoS": 514,
    "Reakcia na incidenty": 437,
    "Aktér hrozby": 280,
    "Ekonomický dopad": 173,
    "Makroekonomický": 129,
    "Kaskádové javy": 123,
    "Socioekonomický": 65,
    "Systémové riziká": 60,
    "CGE modely rovnováhy": 46,
    "Prelievanie": 40,
    "Vstup-výstup": 9,
    "Vypočítateľná všeobecná rovnováha": 4,
}


class TreemapTests(unittest.TestCase):
    def test_summary_reader_supports_excel_and_reports_path_errors(self) -> None:
        with tempfile.TemporaryDirectory(dir=".") as temporary_directory:
            root = Path(temporary_directory)
            with self.assertRaisesRegex(FileNotFoundError, "does not exist"):
                read_corpus_summary(root / "missing.xlsx")

            unsupported = root / "summary.txt"
            unsupported.write_text("not a table", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "XLSX"):
                read_corpus_summary(unsupported)

            excel_path = root / "summary.xlsx"
            pd.DataFrame({"value": [1]}).to_excel(excel_path, index=False)
            self.assertEqual(read_corpus_summary(excel_path).iloc[0]["value"], 1)

    def test_aggregates_language_variants_without_hard_coded_counts(self) -> None:
        summary = pd.DataFrame(
            [
                {"Typ": "Termin", "Termin": "gdp", "Frekvencia_v_korpuse": 10},
                {"Typ": "Termin", "Termin": "bip", "Frekvencia_v_korpuse": 2},
                {"Typ": "Termin", "Termin": "incident", "Frekvencia_v_korpuse": 7},
            ]
        )
        values = aggregate_concept_values(summary)
        self.assertEqual(values["HDP"], 12)
        self.assertEqual(values["Incident"], 7)
        self.assertEqual(values["Malware"], 0)

    def test_layout_uses_original_nonlinear_presentation_weight(self) -> None:
        values = {concept: 1 for concept in CONCEPT_TERMS}
        values["Incident"] = 16
        expected = 16**DEFAULT_STYLE.exponent + DEFAULT_STYLE.offset
        self.assertTrue(math.isclose(layout_weight("Incident", values), expected))

    def test_layout_contains_every_concept_and_fills_canvas(self) -> None:
        values = {concept: index for index, concept in enumerate(CONCEPT_TERMS, start=1)}
        boxes = build_layout(values)
        self.assertEqual(set(boxes), set(CONCEPT_TERMS))
        total_area = sum(width * height for _, _, width, height in boxes.values())
        self.assertTrue(math.isclose(total_area, 6_000.0, rel_tol=1e-9))

        for name, (x, y, width, height) in boxes.items():
            with self.subTest(name=name):
                self.assertGreater(width, 0)
                self.assertGreater(height, 0)
                self.assertGreaterEqual(x, 0)
                self.assertGreaterEqual(y, 0)
                self.assertLessEqual(x + width, 100.0 + 1e-9)
                self.assertLessEqual(y + height, 60.0 + 1e-9)

        for (first_name, first), (second_name, second) in combinations(boxes.items(), 2):
            first_x, first_y, first_width, first_height = first
            second_x, second_y, second_width, second_height = second
            overlap_width = min(first_x + first_width, second_x + second_width) - max(
                first_x, second_x
            )
            overlap_height = min(first_y + first_height, second_y + second_height) - max(
                first_y, second_y
            )
            self.assertFalse(
                overlap_width > 1e-9 and overlap_height > 1e-9,
                f"{first_name!r} overlaps {second_name!r}",
            )

    def test_layout_preserves_original_fixed_splits(self) -> None:
        values = {concept: index for index, concept in enumerate(CONCEPT_TERMS, start=1)}
        boxes = build_layout(values)
        input_output = boxes["Vstup-výstup"]
        equilibrium = boxes["Vypočítateľná všeobecná rovnováha"]
        combined_height = input_output[3] + equilibrium[3]
        self.assertTrue(math.isclose(input_output[3] / combined_height, 0.51))
        self.assertEqual(input_output[0], equilibrium[0])
        self.assertGreater(equilibrium[1], input_output[1])
        self.assertEqual(boxes["Incident"][0], 0.0)
        self.assertGreater(boxes["Dodávateľský reťazec"][1], boxes["Incident"][1])
        self.assertGreater(boxes["Odolnosť"][0], boxes["Incident"][0])

    def test_legacy_values_keep_known_original_coordinates(self) -> None:
        boxes = build_layout(LEGACY_VALUES)
        expected = {
            "Incident": (0.0, 0.0, 18.225276716172, 30.868959718415),
            "Odolnosť": (36.046458806818, 0.0, 24.469980564769, 21.698917467328),
            "Vstup-výstup": (
                84.326288689171,
                50.776753413434,
                15.673711310829,
                4.703855759148,
            ),
        }
        for name, expected_rectangle in expected.items():
            with self.subTest(name=name):
                for actual, expected_coordinate in zip(
                    boxes[name], expected_rectangle, strict=True
                ):
                    self.assertAlmostEqual(actual, expected_coordinate, places=9)

    def test_validation_rejects_zero_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            validate_input({concept: 0 for concept in CONCEPT_TERMS})

    def test_validation_rejects_wrong_keys_and_boolean_values(self) -> None:
        valid = {concept: 1 for concept in CONCEPT_TERMS}
        missing = dict(valid)
        missing.pop("Incident")
        extra = {**valid, "Unknown": 1}
        boolean = {**valid, "Incident": True}

        for values in (missing, extra):
            with self.subTest(keys=set(values)), self.assertRaisesRegex(ValueError, "keys differ"):
                validate_input(values)
        with self.assertRaisesRegex(ValueError, "positive integers"):
            validate_input(boolean)

    def test_aggregation_rejects_negative_and_fractional_frequencies(self) -> None:
        invalid_values = ((-1, "negative"), (1.5, "non-integer"))
        for frequency, expected_message in invalid_values:
            summary = pd.DataFrame(
                [
                    {
                        "Typ": "Termin",
                        "Termin": "incident",
                        "Frekvencia_v_korpuse": frequency,
                    }
                ]
            )
            with (
                self.subTest(frequency=frequency),
                self.assertRaisesRegex(ValueError, expected_message),
            ):
                aggregate_concept_values(summary)

    def test_aggregation_rejects_summary_without_configured_terms(self) -> None:
        summary = pd.DataFrame([{"Typ": "Termin", "Termin": "unmapped", "Frekvencia_v_korpuse": 1}])
        with self.assertRaisesRegex(ValueError, "configured concept terms"):
            aggregate_concept_values(summary)

    def test_validation_detects_internal_mapping_mismatches(self) -> None:
        values = {concept: 1 for concept in CONCEPT_TERMS}
        invalid_globals: tuple[tuple[str, object, str], ...] = (
            ("COLORS", {}, "Colors"),
            ("ALL_ITEMS", (), "Layout groups"),
            ("DRAW_ORDER", (), "Draw order"),
        )
        for attribute, replacement, expected_message in invalid_globals:
            with (
                self.subTest(attribute=attribute),
                patch.object(treemap_module, attribute, replacement),
                self.assertRaisesRegex(ValueError, expected_message),
            ):
                validate_input(values)

    def test_vertical_split_accepts_an_explicit_ratio(self) -> None:
        left, right = _split_vertical(
            (0.0, 0.0, 10.0, 5.0),
            (),
            (),
            {},
            DEFAULT_STYLE,
            ratio_override=0.4,
        )
        self.assertEqual(left, (0.0, 0.0, 4.0, 5.0))
        self.assertEqual(right, (4.0, 0.0, 6.0, 5.0))

    def test_label_helpers_have_safe_tiny_box_fallbacks(self) -> None:
        self.assertEqual(_wrap_label("", 5), [""])
        lines, label_size, value_size = _fit_text("Tiny label", 1, 0.01, 0.01)
        self.assertEqual(lines, ["Tiny", "label"])
        self.assertEqual((label_size, value_size), (5.5, 7.0))

    def test_style_rejects_invalid_rendering_parameters(self) -> None:
        invalid_styles = (
            {"exponent": 0},
            {"offset": -1},
            {"dpi": 0},
            {"figure_size": (16.0, 0.0)},
        )
        for options in invalid_styles:
            with self.subTest(options=options), self.assertRaises(ValueError):
                TreemapStyle(**options)

    def test_relative_luminance_uses_wcag_endpoints(self) -> None:
        self.assertEqual(relative_luminance("#000000"), 0.0)
        self.assertEqual(relative_luminance("#FFFFFF"), 1.0)

    def test_relative_luminance_rejects_invalid_hex_color(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid color"):
            relative_luminance("black")

    def test_missing_summary_columns_are_reported(self) -> None:
        with self.assertRaisesRegex(ValueError, "required columns"):
            aggregate_concept_values(pd.DataFrame({"Termin": ["gdp"]}))


if __name__ == "__main__":
    unittest.main()

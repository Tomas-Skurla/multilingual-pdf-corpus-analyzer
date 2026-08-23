from __future__ import annotations

import io
import json
import runpy
import sys
import tempfile
import unittest
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from corpus_analysis.evaluation import (
    GOLD_COUNT,
    KEY_COLUMNS,
    PREDICTED_COUNT,
    evaluate_annotations,
    evaluation_main,
    load_annotations,
    load_predictions,
    write_evaluation_outputs,
)


def gold_rows() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Subor": "english.pdf",
                "Kategoria": "A_Technicko_procesne",
                "Termin": "incident response",
                GOLD_COUNT: 2,
                "Jazyk": "en",
            },
            {
                "Subor": "slovak.pdf",
                "Kategoria": "A_Technicko_procesne",
                "Termin": "kybernetická bezpečnosť",
                GOLD_COUNT: 0,
                "Jazyk": "sk",
            },
            {
                "Subor": "german.pdf",
                "Kategoria": "B_Makroekonomicke_a_kaskadove",
                "Termin": "lieferkette",
                GOLD_COUNT: 1,
                "Jazyk": "de",
            },
            {
                "Subor": "french.pdf",
                "Kategoria": "B_Makroekonomicke_a_kaskadove",
                "Termin": "pib",
                GOLD_COUNT: 0,
                "Jazyk": "fr",
            },
        ]
    )


class EvaluationMetricTests(unittest.TestCase):
    def test_perfect_multilingual_counts_write_auditable_outputs(self) -> None:
        gold = gold_rows()
        predictions = gold.loc[gold[GOLD_COUNT] > 0, KEY_COLUMNS].copy()
        predictions[PREDICTED_COUNT] = [2, 1]

        result = evaluate_annotations(gold, predictions)

        self.assertEqual(result.summary["precision"], 1.0)
        self.assertEqual(result.summary["recall"], 1.0)
        self.assertEqual(result.summary["f1"], 1.0)
        self.assertEqual(result.summary["exact_count_accuracy"], 1.0)
        self.assertEqual(result.summary["mean_absolute_count_error"], 0.0)
        self.assertEqual(result.summary["annotated_documents"], 4)
        self.assertEqual(result.details["Vysledok"].tolist(), ["TP", "TN", "TP", "TN"])

        with tempfile.TemporaryDirectory(dir=".") as directory:
            created = write_evaluation_outputs(result, Path(directory))
            self.assertTrue(all(path.is_file() for path in created))
            summary = json.loads(created[2].read_text(encoding="utf-8"))
            self.assertEqual(summary["expected_occurrences"], 3)
            self.assertEqual(summary["predicted_occurrences"], 3)

    def test_false_positives_false_negatives_count_error_and_extras_are_visible(self) -> None:
        predictions = pd.DataFrame(
            [
                ["english.pdf", "A_Technicko_procesne", "incident response", 1],
                ["slovak.pdf", "A_Technicko_procesne", "kybernetická bezpečnosť", 1],
                ["unreviewed.pdf", "A_Technicko_procesne", "malware", 4],
            ],
            columns=[*KEY_COLUMNS, PREDICTED_COUNT],
        )

        result = evaluate_annotations(gold_rows(), predictions, strict=False)

        self.assertEqual(result.summary["true_positive"], 1)
        self.assertEqual(result.summary["true_negative"], 1)
        self.assertEqual(result.summary["false_positive"], 1)
        self.assertEqual(result.summary["false_negative"], 1)
        self.assertEqual(result.summary["precision"], 0.5)
        self.assertEqual(result.summary["recall"], 0.5)
        self.assertEqual(result.summary["f1"], 0.5)
        self.assertEqual(result.summary["exact_count_accuracy"], 0.25)
        self.assertEqual(result.summary["mean_absolute_count_error"], 0.75)
        self.assertEqual(result.summary["unannotated_prediction_rows"], 1)
        self.assertEqual(result.details["Vysledok"].tolist(), ["TP", "FP", "FN", "TN"])

        with self.assertRaisesRegex(ValueError, "first unannotated key"):
            evaluate_annotations(gold_rows(), predictions)

    def test_header_only_predictions_correctly_score_an_all_negative_gold_set(self) -> None:
        gold = gold_rows().iloc[[1, 3]].copy()
        empty_predictions = pd.DataFrame(columns=[*KEY_COLUMNS, PREDICTED_COUNT])

        result = evaluate_annotations(gold, empty_predictions)

        self.assertEqual(result.summary["precision"], 0.0)
        self.assertEqual(result.summary["recall"], 0.0)
        self.assertEqual(result.summary["f1"], 0.0)
        self.assertEqual(result.summary["exact_count_accuracy"], 1.0)


class EvaluationInputTests(unittest.TestCase):
    def test_checked_in_golden_fixture_is_runnable(self) -> None:
        fixture_root = Path(__file__).resolve().parents[1] / "examples" / "golden"

        annotations = load_annotations(fixture_root / "annotations.csv")
        predictions = load_predictions(fixture_root / "predictions.csv")
        result = evaluate_annotations(annotations, predictions)

        self.assertEqual(len(annotations), 8)
        self.assertEqual(len(predictions), 6)
        self.assertEqual(result.summary["f1"], 1.0)
        self.assertEqual(result.summary["exact_count_accuracy"], 1.0)

    def test_csv_and_xlsx_inputs_are_autodetected(self) -> None:
        with tempfile.TemporaryDirectory(dir=".") as directory:
            root = Path(directory)
            annotations_path = root / "annotations.csv"
            predictions_path = root / "predictions.xlsx"
            gold_rows().to_csv(annotations_path, index=False, sep=";")
            predictions = gold_rows().iloc[[0]][KEY_COLUMNS].copy()
            predictions[PREDICTED_COUNT] = 2
            predictions.to_excel(predictions_path, index=False)

            loaded_gold = load_annotations(annotations_path)
            loaded_predictions = load_predictions(predictions_path)

            self.assertEqual(len(loaded_gold), 4)
            self.assertEqual(loaded_predictions[PREDICTED_COUNT].tolist(), [2])

    def test_missing_unsupported_and_malformed_inputs_fail_with_context(self) -> None:
        with tempfile.TemporaryDirectory(dir=".") as directory:
            root = Path(directory)
            with self.assertRaisesRegex(FileNotFoundError, "does not exist"):
                load_annotations(root / "missing.csv")

            unsupported = root / "annotations.json"
            unsupported.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                load_annotations(unsupported)

        invalid_tables = (
            (pd.DataFrame(), "missing columns"),
            (pd.DataFrame(columns=[*KEY_COLUMNS, GOLD_COUNT]), "cannot be empty"),
            (
                pd.DataFrame([["", "category", "term", 1]], columns=[*KEY_COLUMNS, GOLD_COUNT]),
                "blank Subor",
            ),
            (
                pd.DataFrame(
                    [["file", "category", "term", "many"]],
                    columns=[*KEY_COLUMNS, GOLD_COUNT],
                ),
                "non-numeric",
            ),
            (
                pd.DataFrame(
                    [["file", "category", "term", -1]],
                    columns=[*KEY_COLUMNS, GOLD_COUNT],
                ),
                "non-negative integers",
            ),
            (
                pd.DataFrame(
                    [
                        ["file", "category", "term", 1],
                        ["file", "category", "term", 1],
                    ],
                    columns=[*KEY_COLUMNS, GOLD_COUNT],
                ),
                "duplicate key",
            ),
        )
        empty_predictions = pd.DataFrame(columns=[*KEY_COLUMNS, PREDICTED_COUNT])
        for frame, message in invalid_tables:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                evaluate_annotations(frame, empty_predictions)


class EvaluationCliTests(unittest.TestCase):
    def test_cli_reports_metrics_and_paths(self) -> None:
        with tempfile.TemporaryDirectory(dir=".") as directory:
            root = Path(directory)
            annotations = root / "gold.csv"
            predictions = root / "predictions.csv"
            output = root / "evidence"
            gold_rows().to_csv(annotations, sep=";", index=False)
            predicted = gold_rows().loc[lambda frame: frame[GOLD_COUNT] > 0, KEY_COLUMNS].copy()
            predicted[PREDICTED_COUNT] = [2, 1]
            predicted.to_csv(predictions, sep=";", index=False)
            standard_output = io.StringIO()

            with redirect_stdout(standard_output):
                status = evaluation_main(
                    [
                        "--annotations",
                        str(annotations),
                        "--predictions",
                        str(predictions),
                        "--output-dir",
                        str(output),
                    ]
                )

            self.assertEqual(status, 0)
            self.assertIn("precision=1.000", standard_output.getvalue())
            self.assertTrue((output / "gold_evaluation_summary.json").is_file())

    def test_cli_and_module_entry_point_return_two_for_missing_inputs(self) -> None:
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as direct:
            evaluation_main(["--annotations", "missing.csv", "--predictions", "also-missing.csv"])
        self.assertEqual(direct.exception.code, 2)

        with (
            patch.object(
                sys,
                "argv",
                [
                    "corpus-evaluate",
                    "--annotations",
                    "missing.csv",
                    "--predictions",
                    "missing.csv",
                ],
            ),
            warnings.catch_warnings(),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as module,
        ):
            warnings.simplefilter("ignore", RuntimeWarning)
            runpy.run_module("corpus_analysis.evaluation", run_name="__main__")
        self.assertEqual(module.exception.code, 2)


if __name__ == "__main__":
    unittest.main()

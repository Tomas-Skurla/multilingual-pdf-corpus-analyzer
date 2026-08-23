"""Evaluate analyzer output against analyst-reviewed document/term counts."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from corpus_analysis.reporting import _write_csv, _write_text

KEY_COLUMNS = ["Subor", "Kategoria", "Termin"]
GOLD_COUNT = "Ocakavana_frekvencia"
PREDICTED_COUNT = "Frekvencia"


@dataclass(slots=True)
class EvaluationResult:
    """Row-level audit data and aggregate classification/count metrics."""

    details: pd.DataFrame
    unannotated_predictions: pd.DataFrame
    summary: dict[str, int | float]


def load_annotations(path: Path) -> pd.DataFrame:
    """Load and validate the human-reviewed golden annotation table."""

    return _validate_table(_read_table(path), GOLD_COUNT, "annotations")


def load_predictions(path: Path) -> pd.DataFrame:
    """Load and validate ``05_terms_by_document`` output."""

    return _validate_table(_read_table(path), PREDICTED_COUNT, "predictions", allow_empty=True)


def evaluate_annotations(
    annotations: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    strict: bool = True,
) -> EvaluationResult:
    """Compare presence and exact counts over the explicitly annotated universe.

    Production output omits zero-frequency terms. Missing prediction rows are
    therefore interpreted as zero. In strict mode, every non-zero production
    row must have a golden annotation so the reported precision cannot silently
    ignore unreviewed matches.
    """

    gold = _validate_table(annotations, GOLD_COUNT, "annotations")
    predicted = _validate_table(predictions, PREDICTED_COUNT, "predictions", allow_empty=True)
    gold_keys = gold[KEY_COLUMNS]
    marked = predicted.merge(gold_keys, on=KEY_COLUMNS, how="left", indicator=True)
    extras = marked.loc[marked["_merge"] == "left_only", [*KEY_COLUMNS, PREDICTED_COUNT]]
    extras = extras.reset_index(drop=True)
    if strict and not extras.empty:
        first = " | ".join(str(extras.iloc[0][column]) for column in KEY_COLUMNS)
        raise ValueError(
            "Predictions contain rows outside the annotated universe; "
            f"first unannotated key: {first}"
        )

    details = gold.merge(
        predicted[[*KEY_COLUMNS, PREDICTED_COUNT]],
        on=KEY_COLUMNS,
        how="left",
        validate="one_to_one",
    )
    details[PREDICTED_COUNT] = details[PREDICTED_COUNT].fillna(0).astype("int64")
    details["Rozdiel"] = details[PREDICTED_COUNT] - details[GOLD_COUNT]
    details["Absolutna_chyba"] = details["Rozdiel"].abs()
    details["Presna_frekvencia_0_1"] = (details["Rozdiel"] == 0).astype("int64")
    expected_presence = details[GOLD_COUNT] > 0
    predicted_presence = details[PREDICTED_COUNT] > 0
    details["Ocakavana_pritomnost_0_1"] = expected_presence.astype("int64")
    details["Predikovana_pritomnost_0_1"] = predicted_presence.astype("int64")
    details["Vysledok"] = [
        _outcome(expected, actual)
        for expected, actual in zip(expected_presence, predicted_presence, strict=True)
    ]

    true_positive = int((expected_presence & predicted_presence).sum())
    true_negative = int((~expected_presence & ~predicted_presence).sum())
    false_positive = int((~expected_presence & predicted_presence).sum())
    false_negative = int((expected_presence & ~predicted_presence).sum())
    precision = _safe_divide(true_positive, true_positive + false_positive)
    recall = _safe_divide(true_positive, true_positive + false_negative)
    summary: dict[str, int | float] = {
        "annotated_rows": len(details),
        "annotated_documents": int(details["Subor"].nunique()),
        "positive_annotations": int(expected_presence.sum()),
        "negative_annotations": int((~expected_presence).sum()),
        "true_positive": true_positive,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(_safe_divide(2 * precision * recall, precision + recall), 6),
        "exact_count_accuracy": round(float(details["Presna_frekvencia_0_1"].mean()), 6),
        "mean_absolute_count_error": round(float(details["Absolutna_chyba"].mean()), 6),
        "expected_occurrences": int(details[GOLD_COUNT].sum()),
        "predicted_occurrences": int(details[PREDICTED_COUNT].sum()),
        "unannotated_prediction_rows": len(extras),
    }
    return EvaluationResult(details, extras, summary)


def evaluate_files(
    annotations_path: Path,
    predictions_path: Path,
    *,
    strict: bool = True,
) -> EvaluationResult:
    return evaluate_annotations(
        load_annotations(annotations_path),
        load_predictions(predictions_path),
        strict=strict,
    )


def write_evaluation_outputs(result: EvaluationResult, output_dir: Path) -> tuple[Path, Path, Path]:
    """Write row-level evidence, unreviewed matches, and machine-readable metrics."""

    details_path = output_dir / "gold_evaluation_details.csv"
    extras_path = output_dir / "gold_unannotated_predictions.csv"
    summary_path = output_dir / "gold_evaluation_summary.json"
    _write_csv(result.details, details_path)
    _write_csv(result.unannotated_predictions, extras_path)
    _write_text(
        json.dumps(result.summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        summary_path,
    )
    return details_path, extras_path, summary_path


def build_evaluation_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="corpus-evaluate",
        description="Compare term-frequency output with analyst-reviewed golden counts.",
    )
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation"))
    parser.add_argument(
        "--allow-unannotated",
        action="store_true",
        help="report rather than reject non-zero predictions missing from the gold table",
    )
    return parser


def evaluation_main(argv: Sequence[str] | None = None) -> int:
    parser = build_evaluation_parser()
    args = parser.parse_args(argv)
    try:
        result = evaluate_files(
            args.annotations,
            args.predictions,
            strict=not args.allow_unannotated,
        )
        created = write_evaluation_outputs(result, args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")

    print(
        "Gold evaluation: "
        f"precision={result.summary['precision']:.3f}, "
        f"recall={result.summary['recall']:.3f}, "
        f"F1={result.summary['f1']:.3f}, "
        f"exact-count={result.summary['exact_count_accuracy']:.3f}."
    )
    for path in created:
        print(f" - {path}")
    return 0


def _read_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation input does not exist: {path}")
    suffix = path.suffix.casefold()
    if suffix == ".xlsx":
        return pd.read_excel(path)
    if suffix in {".csv", ".tsv", ".txt"}:
        return pd.read_csv(path, sep=None, engine="python")
    raise ValueError(f"Unsupported evaluation input format: {path.suffix or '<none>'}")


def _validate_table(
    frame: pd.DataFrame,
    count_column: str,
    label: str,
    *,
    allow_empty: bool = False,
) -> pd.DataFrame:
    result = frame.copy()
    result.columns = [str(column).strip() for column in result.columns]
    required = [*KEY_COLUMNS, count_column]
    missing = [column for column in required if column not in result.columns]
    if missing:
        raise ValueError(f"{label.capitalize()} are missing columns: {', '.join(missing)}")
    if result.empty and not allow_empty:
        raise ValueError(f"{label.capitalize()} cannot be empty")

    for column in KEY_COLUMNS:
        result[column] = result[column].astype("string").str.strip()
        if result[column].isna().any() or (result[column] == "").any():
            raise ValueError(f"{label.capitalize()} contain a blank {column} value")

    try:
        numeric = pd.to_numeric(result[count_column], errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label.capitalize()} contain a non-numeric {count_column}") from error
    invalid = numeric.isna() | (numeric < 0) | (numeric % 1 != 0)
    if invalid.any():
        raise ValueError(f"{label.capitalize()} counts must be non-negative integers")
    result[count_column] = numeric.astype("int64")

    duplicate_rows = result.loc[result.duplicated(KEY_COLUMNS, keep=False), KEY_COLUMNS]
    if not duplicate_rows.empty:
        first = " | ".join(str(duplicate_rows.iloc[0][column]) for column in KEY_COLUMNS)
        raise ValueError(f"{label.capitalize()} contain a duplicate key: {first}")
    return result


def _outcome(expected: bool, predicted: bool) -> str:
    if expected:
        return "TP" if predicted else "FN"
    return "FP" if predicted else "TN"


def _safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


if __name__ == "__main__":
    raise SystemExit(evaluation_main())

"""Run the unit suite and require 100% line coverage of corpus_analysis."""

from __future__ import annotations

import ast
import os
import sys
import tokenize
import unittest
from collections import Counter
from pathlib import Path
from types import CodeType, FrameType
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "corpus_analysis"
SOURCE_PREFIX = os.path.normcase(f"{SOURCE_ROOT.resolve()}{os.sep}")


def _source_filename(frame: FrameType) -> str | None:
    filename = os.path.normcase(os.path.abspath(frame.f_code.co_filename))
    return filename if filename.startswith(SOURCE_PREFIX) else None


def _executable_lines(code: CodeType) -> set[int]:
    # Python 3.14 emits lazy annotation helpers that are not production bodies.
    if code.co_name == "__annotate__" and code.co_varnames[:1] == ("format",):
        return set()

    lines = {
        line_number
        for _start, _end, line_number in code.co_lines()
        if line_number is not None and line_number > 0
    }
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            lines.update(_executable_lines(constant))
    return lines


def _docstring_lines(source: str) -> set[int]:
    lines: set[int] = set()
    containers = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, containers) or not node.body:
            continue
        expression = node.body[0]
        if not (
            isinstance(expression, ast.Expr)
            and isinstance(expression.value, ast.Constant)
            and isinstance(expression.value.value, str)
        ):
            continue
        end_lineno = expression.end_lineno or expression.lineno
        lines.update(range(expression.lineno, end_lineno + 1))
    return lines


def _coverable_lines(path: Path) -> set[int]:
    with tokenize.open(path) as source_file:
        source = source_file.read()
    code = compile(source, str(path), "exec")
    return _executable_lines(code).difference(_docstring_lines(source))


def main() -> int:
    counts: Counter[tuple[str, int]] = Counter()

    def trace_source(frame: FrameType, event: str, _argument: Any) -> Any:
        filename = _source_filename(frame)
        if event == "call":
            return trace_source if filename is not None else None
        if event == "line" and filename is not None:
            counts[(filename, frame.f_lineno)] += 1
        return trace_source

    sys.path.insert(0, str(PROJECT_ROOT))
    previous_trace = sys.gettrace()
    sys.settrace(trace_source)
    try:
        suite = unittest.defaultTestLoader.discover(str(PROJECT_ROOT / "tests"))
        result = unittest.TextTestRunner(verbosity=1).run(suite)
    finally:
        sys.settrace(previous_trace)
        sys.path.remove(str(PROJECT_ROOT))
    if not result.wasSuccessful():
        return 1

    total_lines = 0
    covered_lines = 0
    missing_by_module: dict[str, list[int]] = {}
    print("\nProduction line coverage:")
    for path in sorted(SOURCE_ROOT.rglob("*.py")):
        coverable = _coverable_lines(path)
        resolved_path = os.path.normcase(str(path.resolve()))
        covered = {
            line_number for line_number in coverable if counts[(resolved_path, line_number)] > 0
        }
        missing = sorted(coverable.difference(covered))
        total_lines += len(coverable)
        covered_lines += len(covered)
        percentage = 100.0 if not coverable else len(covered) * 100 / len(coverable)
        module = str(path.relative_to(SOURCE_ROOT))
        print(f"  {module:<24} {len(covered):>3}/{len(coverable):<3} {percentage:6.2f}%")
        if missing:
            missing_by_module[module] = missing

    percentage = 100.0 if not total_lines else covered_lines * 100 / total_lines
    print(f"  {'TOTAL':<24} {covered_lines:>3}/{total_lines:<3} {percentage:6.2f}%")
    if missing_by_module:
        for module, missing in missing_by_module.items():
            print(f"Missing {module}: {', '.join(map(str, missing))}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

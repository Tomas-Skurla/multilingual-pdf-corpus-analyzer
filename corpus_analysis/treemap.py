"""Render the corpus summary with the project's original presentation layout."""

from __future__ import annotations

import argparse
import math
import re
import textwrap
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import matplotlib as mpl
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from corpus_analysis.dictionary import CONCEPT_TERMS

Rect: TypeAlias = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class TreemapStyle:
    exponent: float = 0.54
    offset: float = 8.0
    figure_size: tuple[float, float] = (16.0, 9.0)
    dpi: int = 240

    def __post_init__(self) -> None:
        if self.exponent <= 0:
            raise ValueError("exponent must be positive")
        if self.offset < 0:
            raise ValueError("offset cannot be negative")
        if self.dpi < 1:
            raise ValueError("dpi must be positive")
        if any(dimension <= 0 for dimension in self.figure_size):
            raise ValueError("figure_size dimensions must be positive")


DEFAULT_STYLE = TreemapStyle()


COLORS = {
    "Incident": "#AFCBF7",
    "Kybernetická bezpečnosť": "#F3BDD2",
    "Odolnosť": "#BFE5CF",
    "Zraniteľnosť": "#F3E28E",
    "Narušenie": "#CBBDEE",
    "Dodávateľský reťazec": "#C9AFE9",
    "Ransomware": "#F3BA7A",
    "Riadenie rizík": "#A9D4EE",
    "Phishing": "#AEE2DE",
    "Malware": "#BCD3E9",
    "Zmierňovanie / mitigácia": "#D3E48E",
    "HDP": "#F3E39A",
    "DDoS": "#EBDD86",
    "Reakcia na incidenty": "#EEC58F",
    "Aktér hrozby": "#E9AA9C",
    "Ekonomický dopad": "#DCA3C0",
    "Makroekonomický": "#A8C8B1",
    "Kaskádové javy": "#C5D3F0",
    "Socioekonomický": "#E6B6A8",
    "Systémové riziká": "#C8B5D9",
    "CGE modely rovnováhy": "#E6D8BE",
    "Prelievanie": "#B9CDE2",
    "Vstup-výstup": "#D9D9D9",
    "Vypočítateľná všeobecná rovnováha": "#EEEEEE",
}
DISPLAY_LABELS = {
    "Makroekonomický": ["Makro-", "ekonomický"],
    "Vypočítateľná všeobecná rovnováha": [
        "Vypočítateľná všeobecná",
        "rovnováha",
    ],
}
FORCED_FONT_SIZES = {
    "Vypočítateľná všeobecná rovnováha": (14.0, 18.0),
}
FONT_SCALE = {
    "Ekonomický dopad": 0.78,
    "Makroekonomický": 0.85,
    "Kaskádové javy": 0.78,
    "Socioekonomický": 0.85,
    "Vstup-výstup": 0.82,
}

LEFT_TOP = ("Incident", "Kybernetická bezpečnosť")
LEFT_BOTTOM = ("Dodávateľský reťazec", "Ransomware", "Riadenie rizík")
RIGHT_TOP = ("Odolnosť", "Zraniteľnosť", "Narušenie")
ROW_A = ("Phishing", "Malware", "Zmierňovanie / mitigácia", "HDP")
ROW_B = (
    "DDoS",
    "Reakcia na incidenty",
    "Aktér hrozby",
    "Ekonomický dopad",
    "Makroekonomický",
    "Kaskádové javy",
)
ROW_C_LEFT = (
    "Socioekonomický",
    "Systémové riziká",
    "CGE modely rovnováhy",
    "Prelievanie",
)
ROW_C_RIGHT = ("Vstup-výstup", "Vypočítateľná všeobecná rovnováha")
ROW_C = ROW_C_LEFT + ROW_C_RIGHT
LEFT_GROUP = LEFT_TOP + LEFT_BOTTOM
RIGHT_GROUP = RIGHT_TOP + ROW_A + ROW_B + ROW_C
ALL_ITEMS = LEFT_GROUP + RIGHT_GROUP
DRAW_ORDER = (
    "Incident",
    "Kybernetická bezpečnosť",
    "Odolnosť",
    "Zraniteľnosť",
    "Narušenie",
    "Dodávateľský reťazec",
    "Ransomware",
    "Riadenie rizík",
    "Phishing",
    "Malware",
    "Zmierňovanie / mitigácia",
    "HDP",
    "DDoS",
    "Reakcia na incidenty",
    "Aktér hrozby",
    "Ekonomický dopad",
    "Makroekonomický",
    "Kaskádové javy",
    "Socioekonomický",
    "Systémové riziká",
    "CGE modely rovnováhy",
    "Prelievanie",
    "Vstup-výstup",
    "Vypočítateľná všeobecná rovnováha",
)


def read_corpus_summary(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Corpus summary does not exist: {path}")
    if path.suffix.casefold() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if path.suffix.casefold() in {".csv", ".tsv"}:
        return pd.read_csv(path, sep=None, engine="python")
    raise ValueError("Summary must be an XLSX, XLS, CSV, or TSV file")


def aggregate_concept_values(
    summary: pd.DataFrame,
    concept_terms: Mapping[str, Sequence[str]] = CONCEPT_TERMS,
) -> dict[str, int]:
    """Aggregate language-specific term rows into display concepts."""

    required = {"Typ", "Termin", "Frekvencia_v_korpuse"}
    missing = required.difference(summary.columns)
    if missing:
        raise ValueError(f"Summary is missing required columns: {', '.join(sorted(missing))}")

    terms = summary.loc[
        summary["Typ"].astype(str).str.casefold() == "termin",
        ["Termin", "Frekvencia_v_korpuse"],
    ].copy()
    terms["Termin"] = terms["Termin"].astype(str).str.casefold().str.strip()
    terms["Frekvencia_v_korpuse"] = pd.to_numeric(terms["Frekvencia_v_korpuse"], errors="raise")
    if (terms["Frekvencia_v_korpuse"] < 0).any():
        raise ValueError("Term frequencies cannot be negative")

    frequencies = terms.groupby("Termin")["Frekvencia_v_korpuse"].sum().to_dict()
    mapped_terms = {
        term.casefold().strip()
        for configured_terms in concept_terms.values()
        for term in configured_terms
    }
    if not mapped_terms.intersection(frequencies):
        raise ValueError("Summary does not contain any configured concept terms")

    values: dict[str, int] = {}
    for concept, configured_terms in concept_terms.items():
        value = sum(
            (float(frequencies.get(term.casefold().strip(), 0)) for term in configured_terms),
            start=0.0,
        )
        if not value.is_integer():
            raise ValueError(f"Concept {concept!r} has a non-integer aggregate frequency")
        values[concept] = int(value)
    return values


def validate_input(values: Mapping[str, int]) -> None:
    expected = set(CONCEPT_TERMS)
    if set(values) != expected:
        missing = sorted(expected.difference(values))
        extra = sorted(set(values).difference(expected))
        raise ValueError(f"Treemap value keys differ; missing={missing}, extra={extra}")
    if set(COLORS) != expected:
        raise ValueError("Colors must contain every concept exactly once")
    if len(ALL_ITEMS) != len(expected) or set(ALL_ITEMS) != expected:
        raise ValueError("Layout groups must contain every concept exactly once")
    if len(DRAW_ORDER) != len(expected) or set(DRAW_ORDER) != expected:
        raise ValueError("Draw order must contain every concept exactly once")
    if any(
        not isinstance(value, int) or isinstance(value, bool) or value <= 0
        for value in values.values()
    ):
        raise ValueError("Treemap values must be positive integers")


def layout_weight(
    name: str,
    values: Mapping[str, int],
    style: TreemapStyle = DEFAULT_STYLE,
) -> float:
    """Return the presentation weight used by the original chart."""

    return math.pow(values[name], style.exponent) + style.offset


def _group_weight(
    names: Iterable[str],
    values: Mapping[str, int],
    style: TreemapStyle,
) -> float:
    return sum(layout_weight(name, values, style) for name in names)


def _split_vertical(
    rect: Rect,
    left_names: Sequence[str],
    right_names: Sequence[str],
    values: Mapping[str, int],
    style: TreemapStyle,
    *,
    ratio_override: float | None = None,
) -> tuple[Rect, Rect]:
    x, y, width, height = rect
    if ratio_override is None:
        left_weight = _group_weight(left_names, values, style)
        total_weight = left_weight + _group_weight(right_names, values, style)
        left_width = width * left_weight / total_weight
    else:
        left_width = width * ratio_override
    return (x, y, left_width, height), (x + left_width, y, width - left_width, height)


def _split_horizontal(
    rect: Rect,
    top_names: Sequence[str],
    bottom_names: Sequence[str],
    values: Mapping[str, int],
    style: TreemapStyle,
    *,
    ratio_override: float | None = None,
) -> tuple[Rect, Rect]:
    x, y, width, height = rect
    if ratio_override is None:
        top_weight = _group_weight(top_names, values, style)
        total_weight = top_weight + _group_weight(bottom_names, values, style)
        top_height = height * top_weight / total_weight

    else:
        top_height = height * ratio_override
    return (x, y, width, top_height), (x, y + top_height, width, height - top_height)


def _split_row(
    rect: Rect,
    names: Sequence[str],
    values: Mapping[str, int],
    style: TreemapStyle,
) -> dict[str, Rect]:
    x, y, width, height = rect
    total_weight = _group_weight(names, values, style)
    boxes: dict[str, Rect] = {}
    current_x = x
    for index, name in enumerate(names):
        item_width = width * layout_weight(name, values, style) / total_weight
        if index == len(names) - 1:
            item_width = x + width - current_x
        boxes[name] = (current_x, y, item_width, height)
        current_x += item_width
    return boxes


def build_layout(
    values: Mapping[str, int],
    style: TreemapStyle = DEFAULT_STYLE,
) -> dict[str, Rect]:
    """Build the original grouped layout using its nonlinear display weights."""
    validate_input(values)
    root: Rect = (0.0, 0.0, 100.0, 60.0)
    boxes: dict[str, Rect] = {}
    left_rect, right_rect = _split_vertical(root, LEFT_GROUP, RIGHT_GROUP, values, style)
    left_top_rect, left_bottom_rect = _split_horizontal(
        left_rect, LEFT_TOP, LEFT_BOTTOM, values, style
    )
    boxes.update(_split_row(left_top_rect, LEFT_TOP, values, style))
    boxes.update(_split_row(left_bottom_rect, LEFT_BOTTOM, values, style))

    right_top_rect, right_bottom_rect = _split_horizontal(
        right_rect, RIGHT_TOP, ROW_A + ROW_B + ROW_C, values, style
    )
    boxes["Odolnosť"], vulnerability_column = _split_vertical(
        right_top_rect,
        ("Odolnosť",),
        ("Zraniteľnosť", "Narušenie"),
        values,
        style,
    )
    boxes["Zraniteľnosť"], boxes["Narušenie"] = _split_horizontal(
        vulnerability_column,
        ("Zraniteľnosť",),
        ("Narušenie",),
        values,
        style,
    )
    row_a_rect, remaining_bottom = _split_horizontal(
        right_bottom_rect, ROW_A, ROW_B + ROW_C, values, style
    )
    row_b_rect, row_c_rect = _split_horizontal(
        remaining_bottom,
        ROW_B,
        ROW_C,
        values,
        style,
        ratio_override=0.60,
    )
    boxes.update(_split_row(row_a_rect, ROW_A, values, style))
    boxes.update(_split_row(row_b_rect, ROW_B, values, style))
    row_c_left_rect, row_c_right_rect = _split_vertical(
        row_c_rect, ROW_C_LEFT, ROW_C_RIGHT, values, style
    )
    boxes.update(_split_row(row_c_left_rect, ROW_C_LEFT, values, style))
    boxes["Vstup-výstup"], boxes["Vypočítateľná všeobecná rovnováha"] = _split_horizontal(
        row_c_right_rect,
        ("Vstup-výstup",),
        ("Vypočítateľná všeobecná rovnováha",),
        values,
        style,
        ratio_override=0.51,
    )
    return boxes


def relative_luminance(hex_color: str) -> float:
    """Return WCAG relative luminance for a six-digit hexadecimal color."""

    if not re.fullmatch(r"#[0-9A-Fa-f]{6}", hex_color):
        raise ValueError(f"Invalid color: {hex_color!r}")
    channels = [int(hex_color[index : index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [
        channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
        for channel in channels
    ]
    red, green, blue = linear
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _wrap_label(label: str, width: int) -> list[str]:
    return textwrap.wrap(
        label,
        width=max(2, width),
        break_long_words=False,
        break_on_hyphens=False,
    ) or [label]


def _fit_text(
    label: str, value: int, width_points: float, height_points: float
) -> tuple[list[str], float, float]:
    value_text = str(value)
    forced_lines = DISPLAY_LABELS.get(label)

    for value_size in (28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6):
        label_size = max(5.5, value_size * 0.72)
        max_characters = max(3, int(width_points * 0.95 / (0.50 * label_size)))
        lines = forced_lines or _wrap_label(label, max_characters)

        label_width = max(len(line) for line in lines) * 0.50 * label_size
        value_width = len(value_text) * 0.55 * value_size

        total_height = len(lines) * 0.95 * label_size + 0.12 * value_size + value_size
        if (
            max(label_width, value_width) <= width_points * 0.99
            and total_height <= height_points * 0.99
        ):
            return lines, label_size, float(value_size)
    return forced_lines or _wrap_label(label, 4), 5.5, 7.0


def draw_treemap(
    boxes: Mapping[str, Rect],
    values: Mapping[str, int],
    style: TreemapStyle = DEFAULT_STYLE,
) -> Figure:
    figure = Figure(figsize=style.figure_size, dpi=style.dpi)
    FigureCanvasAgg(figure)
    axis = figure.add_axes((0.01, 0.01, 0.98, 0.98))
    axis.set_xlim(0, 100)
    axis.set_ylim(60, 0)
    axis.axis("off")

    x_scale = figure.get_figwidth() * 72 * 0.98 / 100
    y_scale = figure.get_figheight() * 72 * 0.98 / 60
    for name in DRAW_ORDER:
        x, y, width, height = boxes[name]
        color = COLORS[name]
        patch = Rectangle((x, y), width, height, facecolor=color, edgecolor="white", linewidth=2.2)
        axis.add_patch(patch)
        lines, label_size, value_size = _fit_text(
            name, values[name], width * x_scale, height * y_scale
        )
        if name in FORCED_FONT_SIZES:
            lines = DISPLAY_LABELS.get(name, lines)
            label_size, value_size = FORCED_FONT_SIZES[name]
        if name in FONT_SCALE:
            label_size *= FONT_SCALE[name]
            value_size *= FONT_SCALE[name]

        text_color = "#222222" if relative_luminance(color) > 0.30 else "white"
        label_height = len(lines) * 0.95 * label_size
        gap_height = 0.12 * value_size
        total_height = label_height + gap_height + value_size
        top = y + height / 2 - (total_height / y_scale) / 2
        label_y = top + (label_height / y_scale) / 2
        value_y = top + (label_height + gap_height + value_size / 2) / y_scale

        label_artist = axis.text(
            x + width / 2,
            label_y,
            "\n".join(lines),
            ha="center",
            va="center",
            fontsize=label_size,
            fontweight="bold",
            color=text_color,
            linespacing=0.95,
            clip_on=True,
        )
        label_artist.set_clip_path(patch)
        value_artist = axis.text(
            x + width / 2,
            value_y,
            str(values[name]),
            ha="center",
            va="center",
            fontsize=value_size,
            fontweight="bold",
            color=text_color,
            clip_on=True,
        )
        value_artist.set_clip_path(patch)

    axis.add_patch(Rectangle((0, 0), 100, 60, fill=False, edgecolor="#DDDDDD", linewidth=1.2))
    return figure


def save_treemap(
    values: Mapping[str, int],
    output_prefix: Path,
    style: TreemapStyle = DEFAULT_STYLE,
) -> tuple[Path, Path]:
    boxes = build_layout(values, style)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    svg_path = output_prefix.with_suffix(".svg")
    png_path = output_prefix.with_suffix(".png")
    rc_parameters = {
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    }
    with mpl.rc_context(rc_parameters):
        figure = draw_treemap(boxes, values, style)
        try:
            figure.savefig(svg_path, format="svg", bbox_inches="tight")
            figure.savefig(png_path, format="png", bbox_inches="tight", dpi=style.dpi)
        finally:
            figure.clear()
    return svg_path, png_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="corpus-treemap",
        description="Build a concept treemap from 02_corpus_summary.xlsx or CSV.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("Vystupy_DP/02_corpus_summary.xlsx"),
        help="Corpus summary produced by corpus-analyze (default: %(default)s)",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        help="Output path without extension (default: next to summary)",
    )
    parser.add_argument("--dpi", type=int, default=240)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        style = TreemapStyle(dpi=args.dpi)
        summary = read_corpus_summary(args.summary)
        values = aggregate_concept_values(summary)
        output_prefix = args.output_prefix or args.summary.parent / "treemap_klucove_pojmy"
        svg_path, png_path = save_treemap(values, output_prefix, style)
    except (FileNotFoundError, OSError, ValueError, pd.errors.ParserError) as error:
        parser.exit(2, f"error: {error}\n")

    print(f"Saved SVG: {svg_path.resolve()}")
    print(f"Saved PNG: {png_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

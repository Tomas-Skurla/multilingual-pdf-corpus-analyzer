# Multilingual PDF Corpus Analyzer

This project extracts text from a PDF corpus, counts a documented multilingual
keyword dictionary, exports reproducible tables, and builds a presentation-weighted
concept treemap. It targets Python 3.10 or newer.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e .
```

Put PDFs anywhere inside `Analyza_Korpus/`, then run:

```bash
corpus-analyze
corpus-evaluate --help
corpus-treemap
```

PDF discovery includes nested directories by default. Use `--no-recursive` to
analyze only files placed directly in the corpus directory.

The original launch commands remain supported:

```bash
python analyza_pdf.py --help
python treemap_graph.py --help
```

Useful options include explicit metadata, custom input and output paths, and a
configurable normalization base:

```bash
corpus-analyze \
  --corpus-dir ./pdfs \
  --output-dir ./results \
  --metadata ./Metadata_Subory.csv

corpus-treemap \
  --summary ./results/02_corpus_summary.xlsx \
  --output-prefix ./results/concepts
```

The optional metadata file may use a detected CSV delimiter. It must contain a unique `Subor` column matching each PDF's path relative to the corpus directory. Duplicate keys fail fast instead of multiplying result rows during a join.

## Run with Docker

The container pins the Python 3.12 runtime dependencies and installs consistent DejaVu and Liberation fonts for headless charts. Input documents are mounted read-only and generated reports are written to a separate host directory.

Build the runtime image and execute the complete container test target:

```bash
docker build --target test -t corpus-analysis:test .
docker build -t corpus-analysis:local .
```

For the Compose workflow, create the two bind-mounted directories first:

```bash
mkdir -p Analyza_Korpus docker-output
docker compose run --rm corpus
```

Override the default directories without editing `compose.yaml`:

```bash
CORPUS_INPUT_DIR=./reviewed-pdfs \
CORPUS_OUTPUT_DIR=./results \
docker compose run --rm corpus
```

The same image exposes all three installed commands. For example:

```bash
docker compose run --rm corpus \
  corpus-evaluate \
    --annotations /input/gold/annotations.csv \
    --predictions /output/05_terms_by_document.csv \
    --output-dir /output/evaluation

docker compose run --rm corpus \
  corpus-treemap \
    --summary /output/02_corpus_summary.xlsx \
    --output-prefix /output/concepts
```

On Linux the runtime user has UID/GID 1000. If the output bind mount belongs to a different account, grant it write access or build a locally adjusted image. OCR remains an explicit preprocessing step and is not silently added to the analysis image.

## Accuracy evaluation

The analyzer can be scored against an independently reviewed golden table:

```bash
corpus-analyze --corpus-dir ./reviewed-pdfs --output-dir ./results
corpus-evaluate \
  --annotations ./gold/annotations.csv \
  --predictions ./results/05_terms_by_document.csv \
  --output-dir ./results/evaluation
```

The annotation table requires `Subor`, `Kategoria`, `Termin`, and
`Ocakavana_frekvencia`. Include reviewed zero rows as well as matches. Missing
prediction rows are interpreted as zero because the analyzer intentionally
exports only non-zero term rows. By default, a non-zero prediction outside the
annotated universe fails the evaluation; `--allow-unannotated` makes those rows
visible without including them in the score.

The evaluator writes row-level TP/TN/FP/FN outcomes, count deltas, unannotated
predictions, and JSON summary metrics: presence precision, recall, F1, exact
count accuracy, and mean absolute count error. `examples/golden/` documents the
format and supplies a runnable interface fixture. That fixture proves the
evaluation path, not real-world accuracy; publish scores only from versioned,
independently reviewed PDFs.

## Outputs

Every table is written as formatted XLSX and, unless `--no-csv` is used, as a
semicolon-delimited UTF-8 CSV. Writes are atomic, so an interrupted export does
not replace a valid prior result.

| File | Purpose |
| --- | --- |
| `01_documents` | Per-document totals, normalized frequencies, and extraction method |
| `02_corpus_summary` | Corpus- and document-frequency rows for categories and terms |
| `03_dictionary` | Auditable terms and their exact/prefix matching mode |
| `04_report.txt` | Human-readable run summary |
| `05_terms_by_document` | Non-zero term counts by document |
| `06_categories_by_document` | Category counts by document, including zeroes |
| `07_contexts` | Limited matching sentence examples |
| `08_problematic_files` | Files that neither extractor could process |
| `09_no_match_files` | Successfully extracted files with no dictionary match |

`corpus-evaluate` creates `gold_evaluation_details.csv`, `gold_unannotated_predictions.csv`, and `gold_evaluation_summary.json` in its separate output directory.

`treemap_klucove_pojmy.svg` and `.png` are derived from `02_corpus_summary`.
Translation variants are aggregated through `CONCEPT_TERMS`; counts are never
duplicated as hard-coded chart data. The chart preserves the original fixed grouping
and sizes each split with the presentation weight `frequency ** 0.54 + 8`. Rectangle
areas are therefore intentionally not literal frequency shares. Every configured
concept must have a positive aggregate frequency.

## Counting method

1. `pdfplumber` extracts first; maintained `pypdf` is the fallback.
2. Unicode is normalized, soft hyphens and line-wrap hyphenation are handled,
   whitespace is flattened, and text is case-folded.
3. Exact matching is the safe default. Intentional linguistic stems are marked
   explicitly as `prefix` rules. Complete words may list only accepted suffixes,
   such as `incident` + `s`. This prevents terms such as `gdp` from matching
   `gdpr`, and `incident` from matching `incidental`.
4. Each dictionary entry is counted independently. Nested entries such as
   `incident` and `incident response` may therefore share a text span. Category
   totals are sums of dictionary-term frequencies, not unique semantic events.
5. Relative frequency is `matches * normalization_base / word_count`.

These rules are centralized in `corpus_analysis/dictionary.py` and covered by
tests. Changing them is a methodological decision and should be versioned with
any regenerated results.

## Design

- `analysis.py` contains the pure per-document counting logic and corpus
  orchestration.
- `pdf_extraction.py` isolates parser fallbacks and per-file failure handling.
- `reporting.py` owns stable output schemas and atomic persistence.
- `evaluation.py` compares production counts with an exhaustive analyst-reviewed
  term/document universe and exposes both classification and count error.
- `treemap.py` validates the summary, aggregates concepts, and reproduces the
  documented fixed grouping and nonlinear presentation weighting.
- The two root scripts are intentionally thin compatibility launchers.

Failures in one corrupt PDF are recorded and do not stop the corpus. Invalid
configuration and ambiguous metadata fail immediately with actionable errors.
Relative PDF paths allow recursive corpora to contain repeated basenames safely.

## Quality checks

The test suite uses only the standard-library runner:

```bash
python -m unittest discover -s tests -v
python scripts/check_coverage.py
python -m compileall -q corpus_analysis tests
```

The coverage command uses Python's tracing hooks, reports every production
module, and exits with an error unless executable-line coverage is exactly 100%.

For a reproducible performance record, run the end-to-end analyzer repeatedly
and save wall-time plus peak Python allocation data:

```bash
python scripts/benchmark_corpus.py \
  --corpus-dir ./reviewed-pdfs \
  --repeats 5 \
  --output ./results/benchmark.json
```

Record the machine, storage, cold/warm-cache policy, PDF count, page count, and
corpus hash beside this JSON before comparing revisions.

## OCR is an explicit preprocessing stage

Image-only PDFs are intentionally not sent to an implicit local or cloud OCR
service. If OCR is methodologically appropriate, preserve the originals and
create a separate, versioned derivative corpus, for example:

```bash
mkdir -p reviewed-pdfs-ocr
ocrmypdf --skip-text --deskew \
  reviewed-pdfs/scanned-example.pdf \
  reviewed-pdfs-ocr/scanned-example.pdf
ocrmypdf --version > reviewed-pdfs-ocr/OCR_TOOL_VERSION.txt
corpus-analyze --corpus-dir reviewed-pdfs-ocr --output-dir results/ocr-run
```

Record language packs and command options with the derivative-corpus hash.
Evaluate OCR and born-digital subsets separately because extraction errors and
term-matching errors are different failure modes.

Optional development checks:

```bash
python -m pip install -e '.[dev]'
ruff check .
mypy corpus_analysis tests scripts analyza_pdf.py treemap_graph.py
```

## Known limitations

- Image-only PDFs require the explicit, versioned OCR preprocessing stage above.
- PDF reading is CPU-bound and currently sequential so logs and outputs remain
  deterministic. Parallel extraction would be a measured optimization for a
  substantially larger corpus.
- The bundled `Vystupy_DP` workbooks are historical outputs. The source corpus
  is not included, so regenerate them before comparing results after dictionary
  or matching-rule changes.

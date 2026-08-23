# Golden-evaluation format

`annotations.csv` demonstrates the required exhaustive annotation format over
four languages, including positive counts and reviewed zero-count boundary
cases. `predictions.csv` is a small interface fixture so reviewers can run the
evaluator immediately:

```bash
corpus-evaluate \
  --annotations examples/golden/annotations.csv \
  --predictions examples/golden/predictions.csv \
  --output-dir build/gold-demo
```

These filenames are illustrative and the CSV pair is not claimed as empirical
accuracy evidence. For a real score, independently select representative PDFs,
have a reviewer count every configured term/document pair (including zeroes),
store the source documents under a versioned corpus identifier, run
`corpus-analyze`, and evaluate its `05_terms_by_document.csv`. Strict mode is the
default: any non-zero prediction outside the reviewed universe fails the run.

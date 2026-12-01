# Iteration 1 restructure 2: analysis moves into the notebook, long functions are split, coupling is reduced

## Context
The updated CLAUDE.md asks for three things:
- No monolithic functions in exploratory work.
- Composable steps once a method is stable.
- Files with high cohesion and low coupling.

`analysis/main.py::run_analysis` was one 171-line function that ran the whole analysis. Now `notebooks/03_analysis.ipynb` runs the analysis one cell per step. The steps that carry methodology are small, tested functions in `src/nep_eval/analysis/`.

Rule for every other change: **behaviour, outputs and public signatures don't change.** Code moved into helpers, and comments moved with the code they describe.

## 1. Analysis: from `main.py` to the notebook
`src/nep_eval/analysis/main.py` is **deleted**. Its contents went to these places:

| Was in `main.py` | Now |
|---|---|
| `SAME_PROVENANCE_KEYS`, `load_processed` | `analysis/conditions.py`, unchanged |
| per-dir loading loop | `conditions.load_condition(processed_dir) -> ProcessedCondition` |
| duplicate-ID, em_horizons, schedule and provenance checks | `conditions.check_comparable(loaded)` (same order, same exception types) |
| score-row loop | `analysis/scores.py::score_table(...)` |
| `COMPARISON_COLUMNS`, `UP_TO_NOTE`, comparison loop | `analysis/comparisons.py`: `comparison_arms(...)` (arm check, exact filter) and `comparison_table(...)` |
| resamples, breakdown loop, performance loop, file writing, provenance | notebook cells |
| `REPO_ROOT` | `provenance.REPO_DIR` (see 3) |

`notebooks/03_analysis.ipynb` cells, each with a markdown heading:
1. Imports and config. The cell raises `FileExistsError` if the analysis directory already exists.
2. Load the conditions.
3. Check comparability.
4. Draw the shared resamples and select the metrics.
5. Score table.
6. Comparisons.
7. Breakdowns.
8. Performance.
9. Write the analysis directory. Everything is computed before `mkdir`, and the output files are the same as before.
10. Figures.
11. Case inspection.

The notebook compares `cap3_vs_no_change_up_to`, because notebook 02 scores only cap3 and the baseline. Before, it set `comparisons=[]`.

## 2. Split functions (`src/`)

| Function | Helpers (private, same file) |
|---|---|
| `inference/worker.py::run_worker` (120 lines, plus a 73-line closure) | `_start_generator`, `_render_batch`, `_generate_batch`. The `run_batch` closure is now about 20 lines. |
| `scoring/rows.py::score_row` (89 lines) | `_identity_columns`, `_parse_prediction`, `_em_columns`, `_evidence_columns`, `_block_rows` |
| `scoring/main.py::run_scoring` (65 lines) | `_check_scoring_config`, `_load_references`, `_resolve_condition`, `_write_processed` |
| `inference/run_dir.py::prepare_run` (48 lines) | `_verify_run_dir`, `_create_run_dir` |

## 3. Cohesion and coupling
- **Helpers used across modules lost their leading underscore:**
  - `append_line`, `emit_progress`
  - `check_config`, `load_selected`
  - `fingerprint_inputs`
  - `check_clusters`, `present_labels`
  - `write_histogram`, `batch_latencies`
  - `_table` became `typed_table`.
- `nep_eval/inspect.py` moved to `nep_eval/analysis/inspect.py`.
- `REPO_DIR` is defined once, in `provenance.py`. The copies in `scoring/main.py`, `inference/run_dir.py` and the old `analysis/main.py` are gone.
- `scoring/resolve.py` imports `Key` from `inference.work` instead of defining its own copy.
- Two stale comments were fixed: one in `tables.py`, and a `run_analysis` reference in `pairing.py`.

## 4. Tests
- `tests/unit/test_analysis_report.py` has an `analyse(config)` helper that runs notebook cells 2-6. The old `run_analysis` tests now call the step functions, and every hand value is still asserted.
  - `note` is now `""` instead of NaN, because the table no longer goes through a CSV round-trip.
  - Removed `test_analysis_dir_exists_raises`, because that check now lives in the notebook.
  - Added `test_load_condition`.
  - The figure test calls `write_histogram` directly, once with data and once without.
- `tests/integration/test_pipeline.py` uses the same helper. Its tests read the score and comparison tables as DataFrames instead of CSVs. The schedule-mismatch test calls `check_comparable`.
- The `analyse` helper is duplicated in the two test files: `tests/unit` isn't on `sys.path` when the integration tests run alone.

## Verification (2026-11-30)
- **Golden regression:** before any edit, the CI pipeline was run with the old code and its outputs were saved. With the new code:
  - `score_table.csv`, `comparisons.csv` and both breakdown CSVs are **byte-identical**.
  - Every `examples.parquet` and `blocks.parquet` is equal, apart from `batch_latency_s` and `batch_duration_s`.
  - `performance.csv` is equal apart from its three timing-derived columns. Wall-clock timings differ between any two runs.
- **Notebook check:** notebook 03's `score_table.csv` equals the golden cap3 and no_change rows exactly (22 rows).
- **Leftover references:** none to `analysis.main`, `run_analysis`, `nep_eval.inspect`, the old underscore names, `REPO_ROOT` or `parents[3]` in `src/`, `tests/` or the notebooks.
- **Lint:** `ruff --select F` passes. The remaining `ruff --select I` findings were already there before this change (sibling `from test_x import` lines and untouched test files).
- **Unit tests:** each file run on its own, 184 passed in all. The 9 HF tests are deselected because torch isn't installed.
- **Integration:** `tests/integration/test_pipeline.py`, 9 passed.
- **Full CI suite:** `uv run pytest -m "not hf"`: **193 passed, 9 deselected**, as before. One test was removed and one was added.
- **`REPO_DIR`:** resolves to the repo root.
- **Notebooks:** 01, 02 and 03 were executed in place on the CI fixtures with `uv run --with nbclient --with ipykernel jupyter-execute --inplace`.
  - Every code cell has outputs except the comment-only platform cell. No cell errored.
  - nbclient added cell ids. The sources of notebooks 01 and 02 are unchanged.

## Intentionally left out
- **`HFCausalGenerator.generate` (63 lines):** not split. torch isn't installed here, so the HF tests can't verify a change.
- **`data._parse_trajectory` (48 lines):** already a linear list of checks.
- **`run_inference`:** already short.
- **No CI run of the notebook.** CI tests the step functions. The notebook's orchestration is checked only by running it.
- **nbclient and ipykernel** were not added to `pyproject.toml`.

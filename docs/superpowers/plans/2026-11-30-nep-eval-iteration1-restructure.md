# Iteration 1 restructure: split analysis.py, inference.py and scoring.py into packages

## Context
`src/nep_eval/analysis.py` (811 lines), `inference.py` (515) and `scoring.py` (360) are too long to review. Each one becomes a package with its own folder. Its contents are split into small modules, with a `main.py` holding the entry point. The aim is high cohesion inside a module and clear differences between modules.

No function, class or docstring changes. Definitions move **verbatim**. Only import statements change, plus the one forced change listed below.

## Rules
- Each definition (function, class, constant, type alias, section comment) moves byte-for-byte to its new module. That includes its leading underscore, so private helpers keep their names. Where a sibling module needs one, it imports it explicitly, e.g. `from nep_eval.analysis.bootstrap import _check_clusters`.
- **Forced change:** `REPO_ROOT` / `REPO_DIR = Path(__file__).resolve().parents[2]` becomes `parents[3]`. The file sits one level deeper now, and `parents[2]` would point provenance's git lookup at `src/`. This is the only value that changes.
- Each package gets an **empty** `__init__.py`, with no re-exports. Importers are updated to the exact submodule. Because the init is empty, `nep_eval.inference.work` doesn't pull in the worker or generator stack.
- Each new module gets a one-line module docstring. Each original module docstring moves whole to the module it describes, as noted below.
- Each module imports only what it uses.
- The old `analysis.py`, `inference.py` and `scoring.py` are deleted. A file and a folder can't share a name.

## New layout

### `src/nep_eval/analysis/`
| Module | Contents | Purpose |
|---|---|---|
| `specs.py` | `MetricSpec`, `_only`, `metric_specs`, `population_counts` | which metrics are computed, on which population |
| `pairing.py` | `assert_same_schedule`, `paired_frames`, `exact_context_ids` | lining up two arms on shared example IDs |
| `bootstrap.py` (gets the original module docstring) | `Interval`, `draw_resamples`, `_check_clusters`, `_cluster_positions`, `_replicate`, `_interval`, `cluster_bootstrap`, `paired_bootstrap`, `_present_labels` | cluster resampling and percentile intervals, for one arm and for pairs |
| `tables.py` | the "# Reporting …" comment, `PERFORMANCE_COLUMNS`, `breakdown`, `_max_or_none`, `performance_table` | per-cell breakdowns and the performance table |
| `figures.py` | `_write_histogram`, `_batch_latencies` | histogram PNGs |
| `main.py` | `REPO_ROOT`, `COMPARISON_COLUMNS`, `SAME_PROVENANCE_KEYS`, `UP_TO_NOTE`, `load_processed`, `run_analysis` | load the processed directories, check they're comparable, assemble and write all outputs |

Import graph, with no cycles:
- `bootstrap` imports `pairing` (`paired_frames`) and `specs` (`MetricSpec`).
- `tables` imports `specs`.
- `main` imports all of the above.

### `src/nep_eval/inference/`
| Module | Contents | Purpose |
|---|---|---|
| `work.py` | `Key`, `WorkItem`, `remaining_work`, `shard` | which keys still need an attempt, and how they're shared out |
| `fingerprint.py` | `_canonical_json`, `_sha256_text`, `_fingerprint_inputs`, `compute_fingerprint` | the hash of the inputs that determine outputs |
| `inputs.py` | `_resolve_exceptions`, `_check_config`, `_load_selected` | config checks and loading the selected split |
| `progress.py` | `_append_line`, `_progress_line`, `_emit_progress` | log lines and heartbeat lines |
| `worker.py` | `RECORD_KEYS`, `_sample_seed`, `_file_name`, `run_worker` | one worker's batches, retries and records |
| `run_dir.py` | `REPO_DIR`, `prepare_run` | creating or verifying a run directory, and segments |
| `main.py` (gets the original module docstring) | `run_inference` | orchestration: workers, spawned processes, heartbeat thread |

Import graph, with no cycles:
- `work` imports nothing from its siblings.
- `progress` imports `work`.
- `worker` imports `inputs`, `progress` and `work`.
- `run_dir` imports `fingerprint`, `inputs`, `progress` and `work`.
- `main` imports `run_dir`, `worker`, `work` and `progress`.

`run_worker` stays at module level in `nep_eval.inference.worker`, so spawned processes can still import it.

### `src/nep_eval/scoring/`
| Module | Contents | Purpose |
|---|---|---|
| `columns.py` | the dtype comment, `IDENTITY_COLUMNS`, `GENERATION_COLUMNS`, `PARSE_COLUMNS`, `QUALITY_COLUMNS`, `BLOCK_COLUMNS`, `RECORD_FIELDS`, `example_columns`, `_table` | the output table schema, and building typed frames |
| `resolve.py` | `Key`, `resolve_items` | one generation status per scheduled key |
| `rows.py` | `output_before_stop`, `score_row` | parse and score one example into rows |
| `main.py` (gets the original module docstring) | `REPO_DIR`, `run_scoring` | read the run, check the dataset, write the tables and provenance |

`resolve.py` imports `remaining_work` from `nep_eval.inference.work`.

## Importers to update
- **`tests/unit/test_analysis_stats.py`:**
  - `MetricSpec`, `metric_specs` and `population_counts` from `analysis.specs`.
  - `assert_same_schedule`, `paired_frames` and `exact_context_ids` from `analysis.pairing`.
  - `cluster_bootstrap`, `draw_resamples` and `paired_bootstrap` from `analysis.bootstrap`.
- **`tests/unit/test_analysis_report.py`:**
  - `MetricSpec` from `specs`.
  - `breakdown` and `performance_table` from `tables`.
  - `load_processed` and `run_analysis` from `analysis.main`.
  - `run_inference` from `inference.main`, and `run_scoring` from `scoring.main`.
- **`tests/unit/test_inference.py`:**
  - `prepare_run` from `inference.run_dir`.
  - `remaining_work` and `shard` from `inference.work`.
  - `run_inference` from `inference.main`.
  - `run_worker` from `inference.worker`.
- **`tests/unit/test_scoring.py`:**
  - `run_inference` from `inference.main`.
  - `BLOCK_COLUMNS` and `example_columns` from `scoring.columns`.
  - `output_before_stop` from `scoring.rows`.
  - `resolve_items` from `scoring.resolve`.
  - `run_scoring` from `scoring.main`.
- **`tests/integration/test_pipeline.py`:** the same mapping for its imports.
- **Notebooks:** only the import lines inside the code cells' source strings change.
  - `notebooks/01_inference.ipynb`: `nep_eval.inference.main`.
  - `notebooks/02_scoring.ipynb`: `nep_eval.analysis.specs` and `nep_eval.scoring.main`.
  - `notebooks/03_analysis.ipynb`: `nep_eval.analysis.main`.

Left as they are: the docs (the iteration 1 spec and plan) still name the old file paths. They are historical records of iteration 1.

## Steps
1. Copy the three original files to a scratch directory, for the verbatim check.
2. Create the three package folders and their modules, as above. Cut and paste the definitions, write the import blocks, and add the empty `__init__.py` files.
3. Delete the three old `.py` files.
4. Update the importers listed above.
5. Run `uv sync --extra test`, so the editable install picks up the new subpackages under `[tool.setuptools.packages.find]`.

## Verification
- **Verbatim check:** a scratch script uses `ast` to pull every top-level definition's source out of the three saved originals. It finds each one in the new modules and asserts the text is identical. The only allowed difference is the `parents[2]→parents[3]` line. It also asserts that no definition was lost or duplicated.
- **Leftover imports:** a search for `from nep_eval.(analysis|inference|scoring) import` must return no matches. Every import should now name a submodule.
- **Unit tests:** each file under `tests/unit/` is run on its own.
- **End-to-end test:** `tests/integration/test_pipeline.py` runs on the simulated fixture trajectories.
- **Full CI suite:** `uv run pytest -m "not hf" -q` should report **193 passed, 9 deselected**, as before.
- **Repo root:** a direct check that `REPO_ROOT` / `REPO_DIR` resolve to the repo root, not `src/`.
- No commits.

## Outcome (2026-11-30)
- **How the modules were made:** a script copied each definition's exact source out of the originals, located by `ast`, into its new module.
- **Verbatim check:** passed.
  - All 28 analysis, 21 inference and 14 scoring definitions are identical.
  - Each one is defined exactly once.
  - Only `REPO_ROOT`/`REPO_DIR` changed, and they resolve to the repo root.
- **Comments not carried over:** only inference.py's three `# ---- <section> ----` dividers ("Pure helpers", "Worker", "Run creation, resume and orchestration"). They labelled sections of the old single file, and each section is now its own module.
- **Import blocks:** formatted with ruff's isort rule. `ruff --select F` reports no unused or undefined names.
- **Tests:**
  - Each unit test file passed on its own, 184 tests in all; the 9 HF tests are deselected without torch.
  - `tests/integration/test_pipeline.py`: 9 passed.
  - `uv run pytest -m "not hf"`: 193 passed, 9 deselected.

# NEP Evaluation Harness — Iteration 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a resumable inference → scoring → analysis pipeline for next-edit prediction, with metrics 1–5 and developer-clustered bootstrap intervals. It is verified by a CPU-only end-to-end suite that uses a deterministic dummy model and hand-computed expected scores.

**Architecture:** A plain Python package (`src/nep_eval/`) of small single-purpose modules, called by three thin notebooks. Inference runs one worker per configured device. Each worker appends to its own JSONL file, and everything is joined by ID, never by position. Scoring and analysis read saved files only and never modify raw observations.

**Tech Stack:** Python 3.11, numpy, pandas, pyarrow, scipy, rapidfuzz, pyyaml, psutil, matplotlib, pytest. Optional extra `hf`: torch, transformers.

**Spec:** `docs/superpowers/specs/2026-11-29-nep-eval-iteration1-design.md`. Research definitions are in `docs/project-context.md`; development rules are in `CLAUDE.md`. Executors must read the spec. Section references below (§) point to it.

## Global Constraints

- **Do not commit anything.** This is a user instruction: leave all changes uncommitted. There are no commit steps.
- **Simplicity and reviewability first.** Write linear functions with Google-style docstrings in plain English. Add no abstraction, option or fallback that a task does not name.
- **Package management uses uv** (user instruction). Run every command as `uv run ...` inside the project `.venv`. Never install into the global interpreter. Where a step says `pytest ...`, run `uv run pytest ...`.
- Python 3.11. Use strict type annotations on every signature, and `pathlib.Path` for paths.
- **torch and transformers may be imported only inside `src/nep_eval/generators/hf_causal.py`.** Everything else, including all tests except those marked `hf`, must run without torch installed.
- Every text file read or write uses `encoding="utf-8"`, and JSON is written with `ensure_ascii=False`. Windows defaults to a different encoding, and code text is non-ASCII.
- Configs are YAML files loaded into frozen dataclasses. Unknown keys and missing required keys raise `ConfigError`.
- Results are joined only by `(example_id, candidate_index)`. Never rely on list order or arrival order.
- Code text is never normalized, stripped or re-encoded by the pipeline. The one exception is the Jaccard metric's `line.strip()`, which is part of its definition.
- **Line splitting (correction to spec §8.2):** use `split_lines(text)` from Task 9 everywhere. It splits on `"\n"` only and keeps line ends. `str.splitlines` also splits on `\r`, `\x0c`, ` ` and others, which would make the diff disagree with the framing and exact-match conventions.
- Statuses are fixed strings:
  - generation: `completed | failed | skipped | missing | baseline`
  - parse: `valid | invalid | no_prediction`
  - temporal reference: `ok | censored`
- Undefined pooled values are `None` with a reason string. Never use `0`, NaN or a guessed value.
- Expected test values come from hand derivations in `tests/fixtures/`. A test must never compute its expected value with the code under test.

## Review Focus

1. **Line separators other than `\n`** (`\r\n`, form feed `\x0c`, ` `) must not create extra lines or blocks. Tested in Task 9, `test_split_lines_only_on_newline`.
2. **Non-ASCII code** (e.g. `"ä"`, `"→"`) must round-trip through dataset loading and the observation store on Windows. Tested in Task 2, `test_non_ascii_round_trip`, and Task 7, `test_store_non_ascii`.
3. **Resuming with a different `batch_size` or `devices`** is allowed and must not raise a fingerprint error. Tested in Task 10, `test_resume_with_changed_batch_size`.
4. **Re-running a finished run** generates nothing, writes no duplicates, and still records a segment. Tested in Task 10, `test_rerun_finished_run_is_noop`.
5. **Raw output with text after the closing fence, or a fence-like line with trailing spaces:** trailing text is ignored, and ```` ``` ```` followed by a space is not a closing line. Tested in Task 4, `test_parse_trailing_text_and_spaced_fence`.

---

## Task Order

Run the tasks in numeric order, with one exception: **do Task 9 before Task 5**, because prompts use `split_lines`. Task 13 (HF backend) can run at any point after Task 6.

## File Structure

```
pyproject.toml                      # Task 1
.github/workflows/ci.yml            # Task 1
src/nep_eval/__init__.py            # Task 1 (empty)
src/nep_eval/config.py              # Task 1: YAML -> dataclasses, all config classes
src/nep_eval/data.py                # Task 2: trajectory schema, load, validate, checksum
src/nep_eval/anchors.py             # Task 3: schedule + visible steps
src/nep_eval/parsing.py             # Task 4: fence_for, frame, parse_fenced_v1
src/nep_eval/prompts.py             # Task 5: registry + basic_diffs_v1
src/nep_eval/generators/__init__.py # Task 6: build_generator factory
src/nep_eval/generators/base.py     # Task 6: request/result types, Generator protocol
src/nep_eval/generators/dummy.py    # Task 6
src/nep_eval/generators/hf_causal.py# Task 13
src/nep_eval/store.py               # Task 7: append-only JSONL + integrity
src/nep_eval/provenance.py          # Task 8: git, packages, platform, CPU memory
src/nep_eval/inference.py           # Task 10: run dir, fingerprint, workers, resume
src/nep_eval/diffs.py               # Task 9: split_lines, Block, extract_blocks, line_work
src/nep_eval/matching.py            # Task 11: LCS, q, max one-to-one assignment
src/nep_eval/metrics/__init__.py    # Task 12 (empty)
src/nep_eval/metrics/common.py      # Task 12: PooledValue, ratio
src/nep_eval/metrics/exact_match.py # Task 12
src/nep_eval/metrics/jaccard.py     # Task 12
src/nep_eval/metrics/edit_f1.py     # Task 12
src/nep_eval/metrics/intervention.py# Task 12
src/nep_eval/metrics/work.py        # Task 12
src/nep_eval/scoring.py             # Task 14
src/nep_eval/analysis.py            # Task 15 (statistics) + Task 16 (reporting)
src/nep_eval/inspect.py             # Task 16
configs/{inference,scoring,analysis}/example.yaml     # Task 17
configs/ci/                                           # Task 17
notebooks/01_inference.ipynb 02_scoring.ipynb 03_analysis.ipynb  # Task 18
scripts/.gitkeep  data_engineering/{scripts,notebooks,configs}/.gitkeep  # Task 1
tests/unit/test_*.py                # per task
tests/fixtures/                     # Task 17
tests/integration/test_pipeline.py  # Task 17
```

The spec's `diagnostics.py` is folded into `inference.py` (timing) and `provenance.py` (memory readings). Each piece is only a few lines, so a separate module would not earn its place.

---

### Task 1: Project scaffold and config loading

**Files:**
- Create: `pyproject.toml`, `.github/workflows/ci.yml`, `src/nep_eval/__init__.py`, `src/nep_eval/config.py`, the `.gitkeep` files listed above, `tests/unit/test_config.py`

**Interfaces:**
- Produces:
  - `class ConfigError(ValueError)`
  - `load_config(path: Path, cls: type[T]) -> T`
  - `save_config(config: object, path: Path) -> None`
  - the frozen dataclasses below, with exactly these fields. Fields with no default are required.

```python
@dataclass(frozen=True)
class DecodingConfig:
    strategy: str                       # "greedy" | "sample"
    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None

@dataclass(frozen=True)
class ModelConfig:
    backend: str                        # "dummy" | "hf_causal"
    model_id: str
    revision: str                       # required immutable commit; for dummy, any label
    tokenizer_id: str
    tokenizer_revision: str
    precision: str                      # "float32" | "float16" | "bfloat16"
    dummy_outputs_path: str | None = None

@dataclass(frozen=True)
class InferenceConfig:
    run_id: str
    condition_id: str
    dataset_path: str
    manifest_path: str
    split: str
    split_policy: str                   # "developer_disjoint" | "none"
    output_root: str
    prompt: str                         # registry name, no default
    context_cap: int
    max_input_tokens: int
    max_new_tokens: int
    num_candidates: int
    batch_size: int
    devices: list[str]                  # one worker per entry: "cpu" or "cuda:<i>"
    max_attempts: int
    expected_exceptions: list[str]      # dotted class paths
    generation_seed: int
    model: ModelConfig
    decoding: DecodingConfig
    progress_interval_s: float = 10.0   # heartbeat period for progress lines (Task 10)

@dataclass(frozen=True)
class ScoringConfig:
    processing_id: str
    output_root: str
    run_dir: str
    dataset_path: str
    predictions: str                    # "model" | "no_change"
    parser: str                         # "fenced_v1"
    candidate_policy: str               # "first"
    em_horizons: list[int]

@dataclass(frozen=True)
class ComparisonConfig:
    name: str
    arm_a: str                          # condition_id
    arm_b: str
    context_match: str                  # "up_to" | "exact"

@dataclass(frozen=True)
class AnalysisConfig:
    analysis_id: str
    output_root: str
    processed_dirs: list[str]
    cluster_unit: str                   # "developer_id" | "trajectory_id"
    n_replicates: int
    bootstrap_seed: int
    confidence: float
    comparisons: list[ComparisonConfig]
    breakdowns: list[str]               # column names, e.g. "context_length_used"
    work_bins: list[float]              # bin edges over work_needed
    max_undefined_replicate_share: float = 0.01
```

- [ ] **Step 1: Write the failing tests** in `tests/unit/test_config.py`:
  - `test_load_nested_config`: a YAML with all `InferenceConfig` fields loads, and `cfg.model.backend == "dummy"`.
  - `test_missing_required_key_raises`: drop `run_id` → `ConfigError` whose message names `run_id`.
  - `test_unknown_key_raises`: add `foo: 1` → `ConfigError` naming `foo`.
  - `test_default_written_on_save`: load an `AnalysisConfig` without `max_undefined_replicate_share`, `save_config`, reload the YAML as a dict, and assert the key equals `0.01`.
- [ ] **Step 2:** Run `pytest tests/unit/test_config.py -v`. Expected: FAIL (import error).
- [ ] **Step 3: Implement `config.py`.** Recurse with `dataclasses.fields` and `typing.get_type_hints`, so a field typed as a dataclass or `list[dataclass]` is built from its sub-dict. Do no type coercion beyond that.
- [ ] **Step 4: Write `pyproject.toml`.**
  - setuptools, src layout, package `nep_eval`
  - `dependencies = ["numpy", "pandas", "pyarrow", "scipy", "rapidfuzz", "pyyaml", "psutil", "matplotlib"]`
  - `optional-dependencies = {hf = ["torch", "transformers"], test = ["pytest"]}`
  - `[tool.pytest.ini_options] markers = ["hf: needs torch and a tiny HF model; not run in CI"]`
- [ ] **Step 5: Write `ci.yml`.** On push and pull_request: ubuntu-latest, `astral-sh/setup-uv`, `uv sync --python 3.11 --extra test`, then `uv run pytest -m "not hf" -v`.
- [ ] **Step 6:** Run `uv sync --python 3.11 --extra test` (creates `.venv/` and `uv.lock`), then `uv run pytest tests/unit/test_config.py -v`. Expected: 4 passed. Add `requires-python = ">=3.11,<3.12"` to `pyproject.toml`.

---

### Task 2: Trajectory data contract

**Files:** Create `src/nep_eval/data.py`, `tests/unit/test_data.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) FileState(file_id: str, content: str, cursor: object | None)`
  - `Step(step_index: int, files: list[FileState], metadata: dict)`
  - `Trajectory(trajectory_id: str, developer_id: str | None, work_id: str | None, split: str, language: str, metadata: dict, steps: list[Step])`
  - helper method `Trajectory.content(i: int) -> str`, which returns `steps[i].files[0].content`
  - `class DataContractError(ValueError)`
  - `load_trajectories(path: Path) -> list[Trajectory]`, which loads and validates
  - `file_sha256(path: Path) -> str`
  - `load_manifest(path: Path) -> dict`, which requires the keys `dataset_name`, `dataset_version`, `normalization`
  - `select_split(trajectories: list[Trajectory], split: str, split_policy: str) -> list[Trajectory]`

- [ ] **Step 1: Write the failing tests.** Build small JSONL files in `tmp_path` with a helper `write_jsonl(path, records)`. Each test below expects `DataContractError` with a message naming the offending `trajectory_id`:
  - `test_duplicate_trajectory_id_raises`
  - `test_missing_field_raises`
  - `test_step_index_not_contiguous_raises` (indices `[0, 2]`)
  - `test_fewer_than_two_steps_raises`
  - `test_multiple_files_per_step_raises`
  - `test_inconsistent_file_id_raises`
  - `test_non_string_content_raises`
  - `test_unknown_split_raises`

  Plus these tests:
  - `test_developer_disjoint_violation_raises`: developer `d1` in both `train` and `test`, with `split_policy="developer_disjoint"`.
  - `test_split_policy_none_allows_overlap`
  - `test_non_ascii_round_trip`: content `"x = 'ä→'\n"` loads back identically.
- [ ] **Step 2:** Run `pytest tests/unit/test_data.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `data.py`** per spec §6. `developer_id` and `work_id` may be null. Valid splits are `{"train", "validation", "test"}`. `select_split` checks developer disjointness across *all* loaded trajectories before filtering.
- [ ] **Step 4:** Run `pytest tests/unit/test_data.py -v`. Expected: all passed.

---

### Task 3: Anchor scheduling and visible context

**Files:** Create `src/nep_eval/anchors.py`, `tests/unit/test_anchors.py`

**Interfaces:**
- Consumes: `Trajectory`, `Step` (Task 2).
- Produces:
  - `@dataclass(frozen=True) ScheduledItem` with fields `example_id: str`, `candidate_index: int`, `trajectory_id: str`, `developer_id: str | None`, `language: str`, `anchor_index: int`, `requested_context_cap: int`, `context_length: int`, `horizon: int`, `available_follow_up: int`
  - `make_example_id(trajectory_id: str, anchor_index: int) -> str`, which returns `f"{trajectory_id}:{anchor_index}"`
  - `build_schedule(trajectories: list[Trajectory], context_cap: int, num_candidates: int) -> list[ScheduledItem]`. Order: trajectories in file order, then anchor, then candidate.
  - `visible_steps(trajectory: Trajectory, anchor_index: int, context_cap: int) -> list[Step]`, which returns steps `max(0, a-c+1) .. a` inclusive

- [ ] **Step 1: Write the failing tests:**
  - `test_ten_states_cap_five`: a 10-step trajectory with cap 5 gives `[s.context_length for s in schedule] == [1, 2, 3, 4, 5, 5, 5, 5, 5]`, `available_follow_up == [9, 8, ..., 1]`, and `horizon` is always 1.
  - `test_two_state_trajectory_single_anchor`: exactly one item, with `context_length == 1` and `available_follow_up == 1`.
  - `test_anchor_set_independent_of_cap`: example IDs are equal for caps 1, 3 and 5.
  - `test_candidates_expand_schedule`: `num_candidates=2` doubles the items, with candidate indices `0, 1` per example.
  - `test_visible_steps_never_include_future`: for every anchor `a`, `max(s.step_index for s in visible_steps(...)) == a`.
- [ ] **Step 2:** Run it and expect FAIL. **Step 3:** Implement. **Step 4:** Run `pytest tests/unit/test_anchors.py -v` and expect all passed.

---

### Task 4: Framing and the `fenced_v1` parser

**Files:** Create `src/nep_eval/parsing.py`, `tests/unit/test_parsing.py`

**Interfaces:**
- Produces:
  - `fence_for(texts: list[str]) -> str`, which returns ``"`" * max(3, longest_backtick_run + 1)`` (§7.3)
  - `frame(text: str, fence: str, info: str = "") -> str`, which returns `fence + info + "\n" + text + "\n" + fence`
  - `@dataclass(frozen=True) ParseResult(status: str, state: str | None, reason: str | None)`, where status is `"valid"` or `"invalid"`
  - `parse_fenced_v1(raw_output: str, fence: str) -> ParseResult`
  - `PARSER_VERSION = "fenced_v1"`

Parser algorithm (spec §8.1 step 4, fixed):
```
if raw starts with fence and (len(raw) == len(fence) or raw[len(fence)] == "\n"):
    -> invalid, "missing_framing_newline"
search i over occurrences of "\n" + fence, left to right:
    end = i + 1 + len(fence)
    if end == len(raw) or raw[end] == "\n":  -> valid, state = raw[:i]
-> invalid, "unterminated"
```

- [ ] **Step 1: Write the failing tests:**
  - `test_fence_length`: `fence_for(["a"]) == "```"`, `fence_for(["x ```` y"]) == "`````"`, and `fence_for([]) == "```"`.
  - `test_spec_examples`, with `F = "```"`:
    - `"\n" + F` → `""`
    - `"x\n" + F` → `"x"`
    - `"x\n\n" + F` → `"x\n"`
    - `"x\n\n\n" + F` → `"x\n\n"`
  - `test_round_trip`: for each text in `["", "x", "x\n", "x\n\n", "a\r\nb\r\n", "s = '```'\n"]`, compute `f = fence_for([text])`, take `framed = frame(text, f)`, and set `raw = framed[len(f) + 1:]` (what the model writes after the prompt's opening line). Assert `parse_fenced_v1(raw, f).state == text`.
  - `test_missing_framing_newline`: `parse_fenced_v1("```", "```")` gives status `invalid` with reason `missing_framing_newline`.
  - `test_unterminated`: `"x = 1\n"` gives reason `unterminated`, and so does `""`.
  - `test_longer_backtick_run_does_not_close`: with fence ```` ``` ````, the raw `"a\n````\nb\n```"` gives state `"a\n````\nb"`.
  - `test_parse_trailing_text_and_spaced_fence`: `"a\n``` \nb\n```\nextra"` gives state `"a\n``` \nb"`.
- [ ] **Step 2:** Run it and expect FAIL. **Step 3:** Implement. **Step 4:** Run `pytest tests/unit/test_parsing.py -v` and expect all passed.

---

### Task 5: Prompt registry and `basic_diffs_v1`

**Files:** Create `src/nep_eval/prompts.py`, `tests/unit/test_prompts.py`

**Interfaces:**
- Consumes: `Step` (Task 2), `fence_for` and `frame` (Task 4).
- Produces:
  - `class ContextOverflow(Exception)`
  - `@dataclass(frozen=True) RenderedPrompt(text: str, fence: str, context_length_used: int, dropped_diffs: int)`
  - `@dataclass(frozen=True) PromptTemplate(name: str, version: str, format: str, render: Callable[[list[Step], str, int, Callable[[str], int]], RenderedPrompt])`
  - `PROMPTS: dict[str, PromptTemplate]`
  - `get_prompt(name: str) -> PromptTemplate`, which raises `KeyError` listing the known names
  - `render_basic_diffs_v1(visible: list[Step], language: str, max_input_tokens: int, count_tokens: Callable[[str], int]) -> RenderedPrompt`

Exact template copy for `basic_diffs_v1` (version `"1"`, format `"completion"`). `{F}` is the fence and `{lang}` is the language.

```
Predict the next version of the file. Write the complete next version between the fence lines. The file starts on the line after the opening fence. The single newline just before the closing fence is not part of the file.

### Recent changes (oldest first)
{each diff as frame(diff_text, F, "diff"), separated by "\n\n"; or the line "(none)"}

### Current file
{frame(current_text, F, lang)}

### Next version
{F}{lang}
```

The prompt ends with that newline. A diff is `"".join(difflib.unified_diff(split_lines(prev), split_lines(next), n=3))`, using `split_lines` from Task 9. If Task 9 is not done yet, implement `split_lines` there first.

Truncation:
1. Start with all `len(visible) - 1` diffs.
2. Compute `F = fence_for([current] + kept_diffs)`, render, and check `count_tokens(text) <= max_input_tokens`.
3. If over budget, drop the oldest diff and repeat.
4. If it still doesn't fit with 0 diffs, raise `ContextOverflow`.
5. `context_length_used = kept_diffs + 1`.

- [ ] **Step 1: Write the failing tests.** Use `count_tokens=len`.
  - `test_no_history_renders_none`: one visible step gives `"(none)"` in the text, `context_length_used == 1`, and a text ending in `"```python\n"`.
  - `test_diffs_oldest_first`: three steps; the first diff appears before the second.
  - `test_truncation_drops_oldest`: set the budget so exactly one diff fits; then `dropped_diffs == 1`, `context_length_used == 2`, and the newest diff is kept.
  - `test_overflow_raises`: a budget smaller than the current file alone raises `ContextOverflow`.
  - `test_fence_lengthened_for_backticks`: a current file containing ```` ```` ```` gives `fence == "`````"`.
  - `test_unknown_prompt_raises`
- [ ] **Step 2:** Run it and expect FAIL. **Step 3:** Implement. **Step 4:** Run `pytest tests/unit/test_prompts.py -v` and expect all passed.

---

### Task 6: Generator protocol and dummy generator

**Files:** Create `src/nep_eval/generators/__init__.py`, `generators/base.py`, `generators/dummy.py`, `tests/unit/test_dummy.py`

**Interfaces:**
- Consumes: `ModelConfig` and `DecodingConfig` (Task 1).
- Produces, in `base.py`:
  - `@dataclass(frozen=True) GenerationRequest(example_id: str, candidate_index: int, attempt_index: int, prompt_text: str, stop_string: str, max_new_tokens: int, seed: int | None, decoding: DecodingConfig)`
  - `@dataclass(frozen=True) GenerationResult(example_id: str, candidate_index: int, raw_output: str, prompt_token_count: int, generated_token_ids: list[int], generated_token_count: int, stop_reason: str, hit_max_new_tokens: bool)`
  - `class Generator(Protocol)` with the attribute `tokenizer_identity: str` and the methods `count_tokens(text: str) -> int`, `warm_up() -> None`, `generate(requests: list[GenerationRequest]) -> list[GenerationResult]`, `synchronize() -> None`, `reset_peak_memory() -> None`, `peak_memory() -> dict[str, int]` and `device_info() -> dict`
- Produces, in `dummy.py`:
  - `class DummyExpectedError(RuntimeError)`
  - `class DummyGenerator` with `__init__(self, outputs_path: Path)`
  - The outputs file is JSONL with rows `{"example_id", "candidate_index", "raw_output"}` or `{"example_id", "candidate_index", "raise": "expected"}`.
- Produces, in `__init__.py`: `build_generator(model: ModelConfig, device: str) -> Generator`. `"dummy"` requires `device == "cpu"`; `"hf_causal"` imports `hf_causal` lazily. Any other backend raises `ValueError`.

Dummy behaviour:
- `tokenizer_identity = "dummy-char"`, and `count_tokens = len`.
- `generated_token_ids` are the characters' `ord` values.
- `stop_reason = "stop_string"` if the stop string is in the output, else `"eos"`. `hit_max_new_tokens = False`.
- `warm_up`, `synchronize` and `reset_peak_memory` do nothing. `peak_memory()` returns `{}`, and `device_info()` returns `{"device": "cpu"}`.
- For a batch containing any `raise` row, raise `DummyExpectedError` for the whole batch. This mimics a GPU out-of-memory error.
- An unknown key raises `KeyError`, because it is a programming error.
- A row may have an optional `"delay_s": float`. If present, the dummy calls `time.sleep(delay_s)` before returning that batch. This is only for testing the progress heartbeat.

- [ ] **Step 1: Write the failing tests:**
  - `test_dummy_returns_lookup_by_id`: the results are aligned to the request IDs even when the requests come in reverse order.
  - `test_dummy_raise_row_raises_expected`
  - `test_dummy_unknown_key_raises_keyerror`
  - `test_dummy_does_not_import_torch`: run a subprocess with `python -c "import nep_eval.generators.dummy, sys; assert 'torch' not in sys.modules"`.
  - `test_build_generator_rejects_dummy_on_cuda`
- [ ] **Step 2:** Run it and expect FAIL. **Step 3:** Implement. **Step 4:** Run `pytest tests/unit/test_dummy.py -v` and expect all passed.

---

### Task 7: Append-only observation store

**Files:** Create `src/nep_eval/store.py`, `tests/unit/test_store.py`

**Interfaces:**
- Produces:
  - `class IntegrityError(ValueError)`
  - `append_records(path: Path, records: list[dict]) -> None`: opens in mode `"a"` with utf-8, writes one `json.dumps(r, ensure_ascii=False)` line per record, then calls `flush()` and `os.fsync()`
  - `read_jsonl(path: Path) -> tuple[list[dict], bool]`: returns the records and `truncated`, which is true when only the final line fails to parse. A bad interior line raises `IntegrityError` naming the file and line number.
  - `read_observations(obs_dir: Path) -> tuple[list[dict], list[str]]`: returns all records from `obs_dir/*.jsonl` in sorted filename order, and the names of files with a truncated tail

- [ ] **Step 1: Write the failing tests:**
  - `test_append_and_read`
  - `test_truncated_last_line_ignored`: append 2 records, then write `'{"example_id": "t'` with no newline. `read_jsonl` gives 2 records and `True`.
  - `test_corrupt_interior_line_raises`
  - `test_store_non_ascii`: `"ä→"` round-trips.
- [ ] **Step 2:** Run it and expect FAIL. **Step 3:** Implement. **Step 4:** Run `pytest tests/unit/test_store.py -v` and expect all passed.

---

### Task 8: Provenance

**Files:** Create `src/nep_eval/provenance.py`, `tests/unit/test_provenance.py`

**Interfaces:**
- Produces:
  - `collect_provenance(repo_dir: Path) -> dict`, with these keys:
    - `git_commit`: a string, or `None`. If `None`, `git_commit_reason` holds `git rev-parse` stderr, e.g. "no commits yet". The repo currently has no commits, so this path will be taken.
    - `git_dirty`: true when `git status --porcelain` is non-empty
    - `python_version` and `platform`
    - `packages`: `importlib.metadata` versions for the base dependencies, plus `torch` and `transformers` when installed; missing ones are `None`
    - `timestamp_utc`: ISO 8601
  - `cpu_rss_bytes() -> int`: a psutil sample. The docstring says it is a sampled reading, not a peak.

- [ ] **Step 1: Write the failing tests:**
  - `test_provenance_keys`: all keys are present, and `packages["numpy"]` is a string.
  - `test_provenance_outside_git_repo`: in `tmp_path`, `git_commit is None` and `git_commit_reason` is a non-empty string.
- [ ] **Step 2:** Run it and expect FAIL. **Step 3:** Implement with `subprocess.run(..., capture_output=True, text=True)`, never raising on git failure. **Step 4:** Run it and expect PASS.

---

### Task 9: Diff and block extraction (`diff_v1`)

**Files:** Create `src/nep_eval/diffs.py`, `tests/unit/test_diffs.py`

**Interfaces:**
- Produces:
  - `split_lines(text: str) -> list[str]`: splits on `"\n"` only and keeps the ends; `""` gives `[]`
  - `@dataclass(frozen=True) Block(op: str, start: int, end: int, payload: str)`, with `op` in `insert | delete | replace` and `[start, end)` in current-file lines
  - `extract_blocks(current: str, other: str) -> list[Block]`
  - `line_work(a: str, b: str) -> int`
  - `DIFF_VERSION = "diff_v1"`
- Policy (spec §8.2):
  - `SequenceMatcher(None, split_lines(a), split_lines(b), autojunk=False).get_opcodes()`
  - each non-equal opcode is one block
  - insert: `[i1, i1)`; delete and replace: `[i1, i2)`
  - payload: inserted lines for insert and replace, removed lines for delete
  - `line_work` is the sum of `(i2 - i1) + (j2 - j1)` over non-equal opcodes

- [ ] **Step 1: Write the failing tests** (hand cases):
  - `test_split_lines_only_on_newline`: `split_lines("a\x0cb c\r\nd")` equals `["a\x0cb c\r\n", "d"]`, and `split_lines("x\n")` equals `["x\n"]`.
  - `test_insert_block`: from `"a\nb\n"` to `"a\nX\nb\n"`, the result is `[Block("insert", 1, 1, "X\n")]` and `line_work == 1`.
  - `test_delete_block`: from `"a\nb\nc\n"` to `"a\nc\n"`, the result is `[Block("delete", 1, 2, "b\n")]` and `line_work == 1`.
  - `test_replace_block`: from `"a\nb\nc\n"` to `"a\nB\nc\n"`, the result is `[Block("replace", 1, 2, "B\n")]` and `line_work == 2`.
  - `test_final_newline_change_is_replace`: from `"a\nb"` to `"a\nb\n"`, the result is `[Block("replace", 1, 2, "b\n")]` and `line_work == 2`.
  - `test_no_change_no_blocks`: `extract_blocks(s, s) == []`.
  - `test_empty_to_text`: from `""` to `"a\n"`, the result is `[Block("insert", 0, 0, "a\n")]`.
- [ ] **Step 2:** Run it and expect FAIL. **Step 3:** Implement. **Step 4:** Run `pytest tests/unit/test_diffs.py -v` and expect all passed.

---

### Task 10: Inference orchestration and resume

**Files:** Create `src/nep_eval/inference.py`, `tests/unit/test_inference.py`, and the small test fixtures `tests/unit/data/infer_trajs.jsonl`, `infer_manifest.yaml` and `infer_dummy.jsonl` (two trajectories of 3 and 2 states, two developers; the dummy has one `raise` row).

**Interfaces:**
- Consumes: Tasks 1–3 and 5–8.
- Produces:
  - `compute_fingerprint(config: InferenceConfig, dataset_sha: str, schedule: list[ScheduledItem], dummy_sha: str | None) -> str`
    - sha256 of canonical JSON (`sort_keys=True`) over: `dataset_sha`, `split`, `split_policy`, a sha of the schedule JSON, prompt name and version, `context_cap`, `max_input_tokens`, `max_new_tokens`, `num_candidates`, `generation_seed`, all `ModelConfig` fields, all `DecodingConfig` fields, and `dummy_sha`
    - `batch_size`, `devices`, `max_attempts` and `expected_exceptions` are **excluded**
  - `remaining_work(schedule: list[ScheduledItem], records: list[dict], max_attempts: int) -> list[tuple[str, int, int]]`
    - returns `(example_id, candidate_index, next_attempt_index)` for keys with no `completed` or `skipped` record and fewer than `max_attempts` `failed` records
    - raises `IntegrityError` on an ID not in the schedule, or on 2+ completed records for one key
  - `shard(items: list, n_workers: int) -> list[list]`: round-robin
  - `run_worker(config: InferenceConfig, run_dir: Path, items: list[tuple[str, int, int]], segment_id: int, worker_id: int, device: str) -> None`
  - `prepare_run(config: InferenceConfig) -> tuple[Path, list[ScheduledItem], int]`: covers steps 1–5 below and returns `(run_dir, schedule, segment_id)`. It is separate so that tests can call `run_worker` directly.
  - `run_inference(config: InferenceConfig) -> Path`: `prepare_run`, then step 6; returns `run_dir`

Run directory layout (exact):
- `run_config.yaml`, `fingerprint.json` (with `{"fingerprint": ..., "inputs": {...}}`), `schedule.jsonl` and `segments.jsonl`
- `observations/seg{S:03d}-w{W:02d}.jsonl`
- `workers/seg{S:03d}-w{W:02d}.json`: `device_info()`, `load_s`, `warm_up_s`
- `logs/seg{S:03d}-w{W:02d}.log`

`run_inference` steps:
1. Load and select data. Build the schedule.
2. If `run_dir` exists: recompute the fingerprint, and raise `IntegrityError("fingerprint mismatch: ...")` if it differs. Otherwise create the files.
3. Read the observations and log truncated files.
4. Compute `remaining_work` and set `segment_id = number of lines in segments.jsonl`.
5. Append the segment line: provenance plus `batch_size`, `devices`, `n_items` and `truncated_files`.
6. If there is one device, call `run_worker` in-process. Otherwise start one `multiprocessing.get_context("spawn").Process` per device, `join` them all, and raise `RuntimeError` naming every worker with a non-zero `exitcode`.

**Progress heartbeat (user requirement):**
- While step 6 runs, a daemon `threading.Thread` in the parent process prints one progress line at least every `progress_interval_s` seconds (default 10). It also appends the same line to `logs/progress.log`.
- It works in serial and multi-worker mode alike, because it only reads `observations/` with `read_observations`. A truncated tail from an in-progress write is expected and ignored here.
- Line format, with counts for the current segment and for the run as a whole:

  `[progress] run=<run_id> seg=<S> elapsed=<s>s scheduled=<n> completed=<n> failed=<n> skipped=<n> remaining=<n> rate=<completed this segment / elapsed> ex/s`

- One final line is printed after the workers finish, and the thread is stopped with a `threading.Event`.

`run_worker` steps:
1. Build the generator, timing the load as `load_s`, then call `warm_up()`, timing it as `warm_up_s`. Write the workers JSON.
2. Group the items into batches of `batch_size` in their given order. For each batch:
   - Render the prompts with `get_prompt(config.prompt)`. A `ContextOverflow` example gets a `skipped` record with reason `context_overflow` and leaves the batch.
   - Build the requests with `stop_string = "\n" + fence`. Set `seed = int(sha256(f"{generation_seed}:{example_id}:{candidate}:{attempt}"), 16) % 2**31` when the strategy is `sample`, and `None` otherwise.
   - Call `reset_peak_memory()`, then `synchronize()` and read `t0`. Call `generate`, then `synchronize()` and read `t1`. Assert the returned keys equal the requested keys.
   - Append one record per request, then log progress.
3. Catch only exception classes resolved from `expected_exceptions` with `importlib`. Write `failed` records for the batch with `error = {type, message, stage: "generate", traceback}`. Any other exception is logged and re-raised.
4. After the pass, retry this worker's failed items one at a time, at batch size 1, until `max_attempts` is reached.
5. If the strategy is `sample` and `batch_size != 1`, raise `ValueError` before loading the model (spec §7.4).

Observation record keys:
- identity: `run_id`, `condition_id`, `segment_id`, `worker_id`, `batch_id`, `example_id`, `candidate_index`, `attempt_index`, `status`
- prompt: `prompt_name`, `prompt_version`, `prompt_text`, `fence`, `context_length_used`, `dropped_diffs`
- all `GenerationResult` fields
- timing and memory: `batch_size`, `batch_latency_s` (t1 − t0), `batch_duration_s` (render through save), `peak_memory`, `cpu_rss_bytes`
- `error` (or null), `skip_reason` (or null)

- [ ] **Step 1: Write the failing tests** (build the configs in Python with a `make_config(tmp_path, **overrides)` helper):
  - `test_serial_run_completes_all`: every scheduled key has exactly one terminal record (`completed`, `skipped` or exhausted `failed`), and the `raise` row has `max_attempts` failed records.
  - `test_fingerprint_mismatch_raises`: rerun with `context_cap` changed → `IntegrityError`.
  - `test_resume_with_changed_batch_size`: run, then delete half the completed lines, then rerun with `batch_size=2`. There is no error, no key has two completed records, and `segments.jsonl` has 2 lines.
  - `test_rerun_finished_run_is_noop`: a second run adds no observation lines, and `segments.jsonl` has 2 lines with `n_items == 0` in the second.
  - `test_truncated_tail_then_resume`: call `run_worker` on the first item only, append `'{"exa'`, then call `run_inference`. Every key ends completed exactly once, the truncated file name is listed in segment 1's `truncated_files`, and the first item was not regenerated (only one completed record for it).
  - `test_out_of_order_workers_match_serial`: call `run_worker` for shard 1, then shard 0, into a fresh run dir set up by `prepare_run`. Compare with the serial run: the `{(example_id, candidate_index): raw_output}` dicts are equal.
  - `test_two_spawn_workers`: `devices=["cpu", "cpu"]` produces two observation files and the same result dict as the serial run.
  - `test_sample_requires_batch_size_one`
  - `test_progress_heartbeat_prints`: with `progress_interval_s=0.05` and a dummy that sleeps 0.3 s per batch (an optional `delay_s` field on dummy rows, read in Task 6), `capsys` output contains at least 2 lines starting with `[progress]`. The last one has `remaining=0`, and `logs/progress.log` contains the same lines.
  - `test_unexpected_exception_stops_run`: give `expected_exceptions=[]` so the dummy's error is unexpected; it must raise `DummyExpectedError`.
  - `test_future_states_not_in_prompt`: set a later step's content to `"SENTINEL_FUTURE"`. No `prompt_text` for an anchor before that step contains it.
- [ ] **Step 2:** Run it and expect FAIL. **Step 3:** Implement. **Step 4:** Run `pytest tests/unit/test_inference.py -v` and expect all passed.

---

### Task 11: Match credit and one-to-one assignment (`match_v1`)

**Files:** Create `src/nep_eval/matching.py`, `tests/unit/test_matching.py`

**Interfaces:**
- Consumes: `Block` (Task 9).
- Produces:
  - `lcs_length(a: str, b: str) -> int`, via `rapidfuzz.distance.LCSseq.similarity(a, b)`
  - `content_credit(a: str, b: str) -> float`: 1.0 if both are empty, 0.0 if one is empty, else `2 * lcs / (len(a) + len(b))`
  - `match_credit(p: Block, r: Block) -> float`: `L * C * O` with strict full-span `L`
  - `max_one_to_one(q: np.ndarray) -> tuple[float, list[tuple[int, int, float]]]`: `scipy.optimize.linear_sum_assignment(q, maximize=True)`; returns the total and only the pairs with `q > 0`; an empty dimension gives `(0.0, [])`
  - `match_blocks(pred: list[Block], ref: list[Block]) -> tuple[float, list[tuple[int, int, float]]]`
  - `MATCH_VERSION = "match_v1"`
- The docstring notes that under strict location each span holds at most one block per side, so the assignment is unique. The solver is kept because it is the definition of $M$, and it stays correct if location matching becomes tolerant.

- [ ] **Step 1: Write the failing tests.** Include a small reference function in the test file:

```python
def lcs_reference(a: str, b: str) -> int:
    row = [0] * (len(b) + 1)
    for ca in a:
        prev = 0
        for j, cb in enumerate(b, 1):
            cur = row[j]
            row[j] = prev + 1 if ca == cb else max(row[j], row[j - 1])
            prev = cur
    return row[-1]
```

  - `test_lcs_matches_reference`: for pairs including `("", "")`, `("abc", "")`, `("abcbdab", "bdcaba")` (LCS 4, hand value), `("aaa", "aa")` and `("df.head()\n", "df.tail()\n")`, assert `lcs_length == lcs_reference`, and `lcs_length("abcbdab", "bdcaba") == 4`.
  - `test_content_credit_hand_values`: `("", "") → 1.0`, `("a", "") → 0.0`, and `("abcd", "abce") → 2*3/8 == 0.75`.
  - `test_match_credit_factors`:
    - the same span, op and payload give 1.0
    - the same span with delete vs replace gives 0.0
    - an overlapping, unequal span (`[1, 3)` vs `[1, 2)`) gives 0.0
    - replace `[1, 2)` with payloads `"abcd\n"` vs `"abce\n"` gives `2*4/10 == 0.8`
  - `test_assignment_beats_greedy`: `q = [[0.9, 0.8], [0.7, 0.0]]` gives a total of `1.5` and pairs `{(0, 1), (1, 0)}`.
  - `test_empty_sets`: `match_blocks([], [b])` gives `(0.0, [])`.
- [ ] **Step 2:** Run it and expect FAIL. **Step 3:** Implement. **Step 4:** Run `pytest tests/unit/test_matching.py -v` and expect all passed.

---

### Task 12: Metrics 1–5 (per-example and pooled)

**Files:** Create `src/nep_eval/metrics/{__init__,common,exact_match,jaccard,edit_f1,intervention,work}.py`, `tests/unit/test_metrics.py`

**Interfaces:**
- Consumes these examples-table columns (defined in Task 14): `is_valid`, `em_h{h}`, `em_h{h}_status`, `jaccard`, `n_pred_blocks`, `n_ref_blocks`, `match_credit`, `work_needed`, `work_remaining`.
- Produces:
  - `common.py`:
    - `@dataclass(frozen=True) PooledValue(value: float | None, numerator: float, denominator: float, n_eligible: int, reason: str | None)`
    - `ratio(numerator: float, denominator: float, n_eligible: int, empty_reason: str) -> PooledValue`, which gives `value=None` and `reason=empty_reason` when `denominator == 0`
  - Per-example functions:
    - `exact_match(predicted: str | None, reference: str) -> int`: 0 when `predicted is None`
    - `line_jaccard(predicted: str, reference: str) -> float`: sets of `line.strip()` over `split_lines`, keeping non-empty results; 1.0 when both are empty
  - Pooled functions, each `(examples: pd.DataFrame) -> dict[str, PooledValue]` and each selecting its own eligible rows:
    - `pooled_em(examples, h)`:
      - `"em_h{h}"`: rows with `em_h{h}_status == "ok"`, numerator = sum of `em_h{h}` with invalid rows counted as 0
      - `"em_h{h}_valid_only"`: the same rows restricted to valid
    - `pooled_jaccard`: `"jaccard_macro"`, the mean over valid rows
    - `pooled_edit`: `"edit_precision"`, `"edit_recall"`, `"edit_f1"`, each a ratio of sums over valid rows, with the F1 denominator `ΣP + ΣR`
    - `pooled_fir`:
      - `"fir"`: the share of valid rows with `n_ref_blocks == 0` that have `n_pred_blocks > 0`
      - `"no_edit_prevalence"`: valid rows with `n_ref_blocks == 0` divided by valid rows
    - `pooled_work`: `"work_reduction"` = `1 − ΣD/ΣW` over valid rows with `work_needed > 0`, with numerator `ΣW − ΣD` and denominator `ΣW`
- Every docstring cites its `project-context.md` equation number.

- [ ] **Step 1: Write the failing tests.** Use small hand DataFrames with the values written out.
  - `test_em_counts_invalid_as_zero`: 4 rows (2 valid hits, 1 valid miss, 1 invalid) give `em_h1 == 0.5` and `em_h1_valid_only == 2/3`.
  - `test_em_censored_excluded`: a censored row is not in `n_eligible`.
  - `test_jaccard_both_empty_is_one`, and `test_jaccard_hand`: lines `{a, b}` vs `{b, c}` give `1/3`.
  - `test_edit_pooled_not_macro`: rows `(M, P, R) = (1, 1, 1)` and `(0, 3, 1)` give `f1 == 2*1/(4+2) == 1/3`. The mean of per-row F1s (0.5) is wrong.
  - `test_edit_f1_unavailable_when_empty`: all `P = R = 0` gives `value is None` with a reason.
  - `test_no_edit_rows_do_not_give_perfect_f1`: a single valid row with `P = R = 0` gives `edit_f1.value is None`.
  - `test_fir_hand`: `E0` has 3 rows, 1 with `P > 0`, so `fir == 1/3` and `n_eligible == 3`.
  - `test_fir_unavailable_empty_e0`
  - `test_work_reduction_hand`: `W = [2, 4]`, `D = [0, 6]` gives `1 − 6/6 == 0.0`; `W = [2]`, `D = [3]` gives `−0.5`.
  - `test_work_excludes_no_edit_targets`
- [ ] **Step 2:** Run it and expect FAIL. **Step 3:** Implement. **Step 4:** Run `pytest tests/unit/test_metrics.py -v` and expect all passed.

---

### Task 13: Hugging Face causal backend

**Files:** Create `src/nep_eval/generators/hf_causal.py`, `tests/unit/test_hf_causal.py` (marked `hf`)

**Interfaces:**
- Consumes: `Generator` protocol, `GenerationRequest` and `GenerationResult` (Task 6).
- Produces: `class HFCausalGenerator` with `__init__(self, model: ModelConfig, device: str)`, implementing every `Generator` method.

Required behaviour (spec §7.4):
- **Loading:** `AutoTokenizer.from_pretrained(tokenizer_id, revision=tokenizer_revision)` and `AutoModelForCausalLM.from_pretrained(model_id, revision=revision, torch_dtype=<precision>)`, moved to `device`, then `eval()`.
- **Device and precision errors:**
  - `float16` or `bfloat16` with `device == "cpu"` raises `ValueError`
  - a `cuda:<i>` device when `torch.cuda.is_available()` is false raises `ValueError`
- **Padding:**
  - `padding_side = "left"`
  - if `pad_token is None`, set `pad_token = eos_token` and record `pad_token_set_to_eos: True` in `device_info()`
- **Generation:** `torch.inference_mode()` with `attention_mask`, `max_new_tokens` from the request, `stop_strings=[request.stop_string]` and `tokenizer=self.tokenizer`.
  - greedy: `do_sample=False`
  - sample: `do_sample=True`, with `temperature`, `top_k` and `top_p` from the decoding settings, and `torch.manual_seed(request.seed)` before the call (batch size 1 is guaranteed upstream)
- **Decoding:** only the tokens after the padded input length, with `skip_special_tokens=False`.
- **Stop reason:**
  - `"max_new_tokens"` if the generated length equals the cap
  - otherwise `"stop_string"` if the stop string is in the output
  - otherwise `"eos"`
- **`device_info()`:** model and tokenizer IDs and revisions, `torch.__version__`, `transformers.__version__`, the CUDA version, the GPU name, total memory and count, and the pad-token fact.
- **`peak_memory()`:** `{"allocated_bytes": torch.cuda.max_memory_allocated(dev), "reserved_bytes": torch.cuda.max_memory_reserved(dev)}` on CUDA, `{}` on CPU.
- **`synchronize()`:** `torch.cuda.synchronize(dev)` on CUDA.

- [ ] **Step 1: Write the test** `test_hf_tiny_model_smoke` (`@pytest.mark.hf`). Use `hf-internal-testing/tiny-random-gpt2` on CPU in float32, with the revision pinned to the commit the implementer resolves once and writes into the test. Generate with greedy decoding and 5 new tokens. Assert `generated_token_count <= 5`, a positive `prompt_token_count`, and that the result key matches.
- [ ] **Step 2:** Add `test_hf_rejects_fp16_on_cpu` (`hf`).
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `uv sync --extra hf --extra test`, then `uv run pytest -m hf tests/unit/test_hf_causal.py -v`. Expected: 2 passed. Then run `uv sync --extra test` (which removes torch from `.venv`) and `uv run pytest -m "not hf"` to confirm the suite passes without torch.

---

### Task 14: Scoring pipeline

**Files:** Create `src/nep_eval/scoring.py`, `tests/unit/test_scoring.py`

**Interfaces:**
- Consumes: Tasks 2, 3, 4, 7, 9, 11 and 12.
- Produces:
  - `resolve_items(schedule: list[ScheduledItem], records: list[dict]) -> dict[tuple[str, int], dict]`
    - each value has `generation_status` (`completed`, `failed`, `skipped` or `missing`), `attempts`, `failure_reason` and `record` (the completed or skipped record, or None)
    - uses the same integrity errors as Task 10
  - `score_row(item: ScheduledItem, resolved: dict, trajectory: Trajectory, em_horizons: list[int], predictions: str) -> tuple[dict, list[dict]]`, which returns one examples row and its block rows
  - `run_scoring(config: ScoringConfig) -> Path`, which writes to `<output_root>/processed/<processing_id>/` and raises if that directory already exists

**`examples.parquet` columns** (exact; analysis depends on them):
- identity: `condition_id`, `run_id`, `example_id`, `candidate_index`, `trajectory_id`, `developer_id`, `language`, `anchor_index`, `requested_context_cap`, `context_length`, `context_length_used`, `available_follow_up`
- generation: `generation_status`, `attempts`, `failure_reason`, `raw_output`, `fence`, `prompt_token_count`, `generated_token_count`, `hit_max_new_tokens`, `stop_reason`, `segment_id`, `worker_id`, `batch_id`, `batch_size`, `batch_latency_s`, `batch_duration_s`, `gpu_peak_allocated_bytes`, `gpu_peak_reserved_bytes`
- parse: `parse_status`, `parse_reason`, `is_valid`, `predicted_state`, `current_state`, `target_state`
- metrics: for each h, `em_h{h}` and `em_h{h}_status`; then `jaccard`, `n_pred_blocks`, `n_ref_blocks`, `match_credit`, `work_needed`, `work_remaining`

**`blocks.parquet` columns:** `example_id`, `candidate_index`, `side` (`pred` or `ref`), `block_index`, `op`, `start`, `end`, `payload`, `payload_len`, `matched_index`, `q`.

Rules:
- `predictions == "model"`:
  - parse only `completed` records with `parse_fenced_v1(raw_output, fence)`
  - an `invalid` result keeps its reason
  - non-completed rows get `parse_status = "no_prediction"`, `is_valid = False`, and `parse_reason` equal to their status (or the failure reason)
- `predictions == "no_change"`:
  - use the run's `schedule.jsonl` only, and ignore its observations
  - `condition_id = "no_change"`, `generation_status = "baseline"`, `predicted_state = current_state`, `is_valid = True`
  - `context_length_used = context_length`
- Columns that need a valid prediction (`jaccard`, `n_pred_blocks`, `match_credit`, `work_remaining`) are null when the prediction is not valid. `n_ref_blocks` and `work_needed` are filled for every row.
- `em_h{h}_status = "censored"` and `em_h{h} = null` when `available_follow_up < h`. Otherwise use `exact_match`, with an invalid prediction counted as 0.
- Only `candidate_policy == "first"` is accepted, i.e. `candidate_index == 0` rows. Anything else raises `ValueError`.
- Write `processing_config.yaml` and `provenance.json`. The provenance includes `PARSER_VERSION`, `DIFF_VERSION`, `MATCH_VERSION`, the run's fingerprint and the dataset sha.

- [ ] **Step 1: Write the failing tests:**
  - `test_resolve_statuses`: hand records give one key each of `completed`, `failed`, `skipped` and `missing`.
  - `test_invalid_row_has_null_quality_columns`
  - `test_censored_em_h2`: an anchor with `available_follow_up == 1` gives `em_h2_status == "censored"`.
  - `test_no_change_baseline_same_ids`: the baseline's `example_id` set equals the schedule's.
  - `test_output_dir_exists_raises`
  - `test_raw_observations_unchanged`: the sha256 of every observation file is the same before and after `run_scoring`.
- [ ] **Step 2:** Run it and expect FAIL. **Step 3:** Implement. **Step 4:** Run `pytest tests/unit/test_scoring.py -v` and expect all passed.

---

### Task 15: Analysis statistics (pooled, bootstrap, paired)

**Files:** Create `src/nep_eval/analysis.py` (statistics part), `tests/unit/test_analysis_stats.py`

**Interfaces:**
- Consumes: Task 12 pooled functions and Task 14 columns.
- Produces:
  - `@dataclass(frozen=True) MetricSpec(key: str, fn: Callable[[pd.DataFrame], dict[str, PooledValue]], population: str)`, with `population` either `"scheduled"` or `"valid"`
  - `metric_specs(em_horizons: list[int]) -> list[MetricSpec]`: EM is `"scheduled"`, everything else is `"valid"`
  - `population_counts(examples: pd.DataFrame) -> dict[str, float]`: scheduled, completed, valid, invalid, failed, skipped, missing, and coverage = valid / scheduled
  - `@dataclass(frozen=True) Interval(estimate: float | None, lower: float | None, upper: float | None, n_replicates: int, n_undefined: int, status: str, reason: str | None)`
  - `draw_resamples(clusters: list[str], n_replicates: int, seed: int) -> list[list[str]]`: uses `numpy.random.default_rng(seed).choice(sorted(clusters), size=len(clusters), replace=True)` per replicate
  - `cluster_bootstrap(examples: pd.DataFrame, cluster_unit: str, spec: MetricSpec, resamples: list[list[str]], confidence: float, max_undefined_share: float) -> dict[str, Interval]`
  - `paired_frames(a: pd.DataFrame, b: pd.DataFrame, population: str) -> tuple[pd.DataFrame, pd.DataFrame]`
  - `paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, cluster_unit: str, spec: MetricSpec, resamples: list[list[str]], confidence: float, max_undefined_share: float) -> dict[str, Interval]`, which gives the interval of `a − b`
  - `assert_same_schedule(a: pd.DataFrame, b: pd.DataFrame) -> None`
  - `exact_context_ids(a: pd.DataFrame, b: pd.DataFrame) -> set[str]`

Rules:
- **Resampling:** a replicate frame is the concatenation of each drawn cluster's rows, with multiplicity. Build it from precomputed row-index arrays, then `iloc`.
- **Missing cluster values:** a null in `cluster_unit` raises `ValueError` telling you to choose another unit.
- **Undefined replicates:** a replicate whose `PooledValue.value is None` is undefined and dropped for that key. For paired comparisons, a replicate is undefined if either side is undefined.
  - If `n_undefined / n_replicates > max_undefined_share`, the interval has `status="unavailable"` and reason `"undefined replicate share {x:.3f} exceeds {t}"`.
  - Otherwise the bounds are `np.quantile(defined, [(1-c)/2, 1-(1-c)/2])` with numpy's default linear method.
- **Estimate:** the full-sample pooled value. If that is `None`, the status is `"unavailable"` with the pooled reason.
- **Paired frames:**
  - both arms are aligned on `example_id` after `assert_same_schedule`
  - `"valid"` population: keep the IDs that are valid in both arms
  - `"scheduled"`: keep all shared IDs
- **Exact context:** `exact_context_ids` returns the IDs where `context_length_used == requested_context_cap` in **both** arms.
- **Schedule mismatch:** `assert_same_schedule` raises `ValueError` listing up to 5 differing IDs per side.

- [ ] **Step 1: Write the failing tests** with a hand frame. Developers `d1` (rows with `(M, P, R) = (1, 1, 1)`), `d2` (`(0, 1, 1)`) and `d3` (`(1, 2, 1)`), all valid.
  - `test_bootstrap_explicit_resamples`: resamples `[["d1", "d1", "d2"], ["d3", "d3", "d3"]]` give replicate F1 values `2*2/(3+3) = 2/3` and `2*3/(6+3) = 2/3`, so `lower == upper == 2/3` with `confidence=0.95`. The estimate is `2*2/(4+3) = 4/7`.
  - `test_cluster_rows_move_together`: give `d1` two rows; a resample `["d1"]` contains both.
  - `test_undefined_replicates_dropped_and_counted`: a FIR frame where only `d2` has a no-edit target. Resamples `[["d1", "d1", "d3"]]` + 99 × `[["d2", "d2", "d2"]]` give `n_undefined == 1` and status `ok`, since 0.01 does not exceed 0.01. With 2 undefined out of 100, the status is `unavailable`.
  - `test_null_cluster_raises`
  - `test_paired_valid_population`: an ID invalid in arm b is excluded from both arms for `"valid"` specs but kept for `"scheduled"`.
  - `test_schedule_mismatch_raises`
  - `test_exact_context_ids`: hand rows with caps 3 and 5 give the expected set.
  - `test_draw_resamples_deterministic`: the same seed gives the same lists.
- [ ] **Step 2:** Run it and expect FAIL. **Step 3:** Implement. **Step 4:** Run `pytest tests/unit/test_analysis_stats.py -v` and expect all passed.

---

### Task 16: Analysis reporting and case inspection

**Files:** Modify `src/nep_eval/analysis.py` (reporting part); create `src/nep_eval/inspect.py` and `tests/unit/test_analysis_report.py`

**Interfaces:**
- Consumes: Task 15 and the Task 14 output directory layout.
- Produces:
  - `load_processed(processed_dir: Path) -> tuple[pd.DataFrame, dict]`: the examples table and the processing config
  - `breakdown(examples: pd.DataFrame, by: str, specs: list[MetricSpec]) -> pd.DataFrame`: one row per group value and metric key, with `n_rows`, `coverage`, `value`, `n_eligible` and `reason`; `by == "work_bin"` uses `pd.cut(work_needed, work_bins, right=False)`
  - `performance_table(examples: pd.DataFrame) -> pd.DataFrame`, per condition, deduplicated on `(segment_id, worker_id, batch_id)`:
    - `n_batches`, `median_batch_latency_s`
    - `generated_tokens_per_s = Σ generated_token_count / Σ batch_latency_s` (numerator and interval named in the column docs)
    - `examples_per_s`, max GPU peak allocated and max GPU peak reserved
    - baseline rows are excluded
  - `run_analysis(config: AnalysisConfig) -> Path`, which writes to `<output_root>/analysis/<analysis_id>/` and raises if it already exists:
    - `score_table.csv`: condition, metric key, estimate, lower, upper, `n_eligible`, `n_undefined`, status, reason, plus every `population_counts` value
    - `comparisons.csv`
    - `breakdown_<by>.csv`
    - `performance.csv`
    - `fig_jaccard_hist.png` and `fig_latency_hist.png`
    - `analysis_config.yaml` and `provenance.json`
    - it asserts that all processed dirs share `em_horizons`
  - `inspect.show_case(examples: pd.DataFrame, example_id: str, condition_id: str) -> str`: a readable text holding the status lines, then the unified diff current→target, then current→predicted (or the parse reason)

- [ ] **Step 1: Write the failing tests:**
  - `test_breakdown_counts`: a hand frame gives the expected `n_rows` per `context_length_used`.
  - `test_performance_dedupes_batches`: 2 rows from one batch with a latency of 2.0 and 10 tokens each give `generated_tokens_per_s == 20/2.0`.
  - `test_show_case_contains_both_diffs`
  - `test_analysis_dir_exists_raises`
- [ ] **Step 2:** Run it and expect FAIL. **Step 3:** Implement, using matplotlib's `Agg` backend. **Step 4:** Run `pytest tests/unit/test_analysis_report.py -v` and expect all passed.

---

### Task 17: CI fixture, hand-computed expected scores, end-to-end test

**Files:**
- Create:
  - `tests/fixtures/trajectories.jsonl` and `manifest.yaml`
  - `tests/fixtures/dummy_outputs.jsonl`
  - `tests/fixtures/expected_scores.yaml` and `expected_scores_derivation.md`
  - `configs/ci/{inference_cap1,inference_cap3,scoring_cap1,scoring_cap3,scoring_baseline,analysis}.yaml`
  - `configs/{inference,scoring,analysis}/example.yaml`
  - `tests/integration/test_pipeline.py`

**Interfaces:**
- Consumes: `run_inference`, `run_scoring`, `run_analysis` and the column names from Task 14.
- The CI configs use placeholder paths. The test rewrites `output_root` to `tmp_path` by loading the config and calling `dataclasses.replace`.

**Fixture requirements** (spec §11; the code text is the implementer's choice):
- About six trajectories of short Python data-science code (pandas and sklearn). There are at least 3 developers, and `d1` owns 2 trajectories. Lengths include two 2-state trajectories and one with ≥ 6 states. All are in the `test` split.
- **Keep every edit payload under 20 characters where soft credit is exercised**, so the LCS can be checked by hand.
- The dummy output table must produce these examples, each named in the derivation file:
  1. exact correct
  2. a no-change target with a no-change prediction
  3. a no-change target with a spurious edit
  4. a wrong edit
  5. a partial edit (soft C)
  6. the same span with a different op
  7. an overlapping but unequal span
  8. an empty predicted state
  9. unterminated output
  10. a `raise` row (failed after `max_attempts=2`)
  11. a context-overflow skip
  12. censored EM at h = 2
  13. an empty current file and an empty target
  14. a final-newline-only change, and a final-newline change plus another edit
  15. multiple trailing newlines
  16. a backtick run in the context (fence lengthened to 4)
  17. a generated delimiter collision
  18. missing framing newline

  For item 11, set `max_input_tokens` in the CI inference configs so exactly one designated example (a long current file) overflows. Do this for both cap configs.
- The dummy raw outputs must be written for the fence each example will receive. The implementer derives the fence with the §7.3 rule by hand and records it in the derivation.

**Expected scores** (`expected_scores.yaml`, computed by hand, never by running package code):
- per example, for the `cap3` condition: `generation_status`, `parse_status`, `parse_reason`, `n_pred_blocks`, `n_ref_blocks`, `match_credit` (an exact fraction string such as `"8/10"`), `work_needed`, `work_remaining`, `jaccard` (a fraction string), `em_h1`, `em_h2` and `em_h2_status`
- pooled for `cap3` and `no_change`: every key from `metric_specs([1, 2])`, with numerator, denominator, `n_eligible` and value (a fraction string or `null` with a reason substring), plus `population_counts`
- `exact_context_ids` for the `cap1` vs `cap3` comparison
- The derivation file shows each example's current, target and predicted text, its blocks, its spans and its LCS working.

- [ ] **Step 1: Write the fixture files and the derivation by hand.** Then cross-check each LCS in the derivation with `lcs_reference` from Task 11's test file, run in a Python shell. This is the only tool use allowed, and it is an independent implementation, not the package code.
- [ ] **Step 2: Write `tests/integration/test_pipeline.py`:**
  - `test_end_to_end_cap3`: run inference, scoring and analysis on the cap3 configs. Compare every per-example expected field with `examples.parquet`, converting fractions with `Fraction(s)` and comparing with `pytest.approx(float(...), abs=1e-12)`. Compare every pooled expected value with the score table's `estimate`, `n_eligible` and population counts.
  - `test_baseline_pooled`: the no-change condition's pooled values equal the expected ones.
  - `test_cap1_vs_cap3_exact_ids`: `exact_context_ids` equals the expected set, and `comparisons.csv` has one row per metric key for each comparison.
  - `test_resume_equivalence`: run cap3 inference twice into separate output roots. In the second, run a worker on the first 3 items, append a truncated line, then resume. The scored `examples.parquet` tables are equal, ignoring the run-specific columns `segment_id`, `worker_id`, `batch_id`, `batch_size` and timing.
  - `test_cross_condition_population_mismatch_raises`: analysis over a processed dir whose dataset has one trajectory removed raises `ValueError`.
- [ ] **Step 3:** Run `pytest tests/integration -v`. Expected: all passed. A mismatch means either the derivation or the code is wrong. Re-derive by hand before changing code, and record which one was wrong in the derivation file.
- [ ] **Step 4:** Run the full suite, `pytest -m "not hf" -v`. Expected: all passed. Record the time taken; it should be under 60 s.

---

### Task 18: Thin notebooks

**Files:** Create `notebooks/01_inference.ipynb`, `02_scoring.ipynb`, `03_analysis.ipynb`

Each notebook has exactly these cells:
1. Markdown: the notebook's purpose and boundary, copied from the `project-context.md` notebook table row.
2. Platform setup, all commented out: Colab Drive mount, `!uv pip install --system -e ".[hf]"` (`!pip install -e ".[hf]"` if uv is unavailable on the platform), Kaggle path note.
3. `CONFIG_PATH = Path("configs/...")`, then load the config and display it.
4. One call: `run_inference(cfg)`, `run_scoring(cfg)` or `run_analysis(cfg)`.
5. Display:
   - inference: the tail of the progress log and the status counts
   - scoring: `population_counts`
   - analysis: `score_table.csv` and one `show_case` call

No other logic goes in the notebooks.

- [ ] **Step 1:** Write the notebooks pointing at the `configs/ci/` configs, with the output root redirected to a local `outputs/` folder in cell 3.
- [ ] **Step 2: Verify linear execution from a fresh kernel.** Run `jupyter nbconvert --to notebook --execute notebooks/01_inference.ipynb --output-dir <scratch>`, then 02 and 03, if jupyter is installed. Otherwise report that the check was not possible. Do not add jupyter to CI.
- [ ] **Step 3:** Add `outputs/` to `.gitignore`. Create `.gitignore` if it doesn't exist.

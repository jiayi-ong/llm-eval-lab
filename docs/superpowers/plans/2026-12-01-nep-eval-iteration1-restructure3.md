# Iteration 1 restructure 3: placeholder areas for EDA and data engineering

## Context
Two areas of work are starting alongside evaluation:
1. **EDA and data validation** of the raw coding sequences. It produces notebooks, written findings and small CSVs. These are committed so the EDA can be shown to others.
2. **Data engineering.** Notebook-based, trajectory-level comparisons of preprocessing and normalisation techniques, plus the stable transformation pipeline. The pipeline produces the normalized trajectory contract (spec §6, enforced by `nep_eval.data`).

Before this change, `data_engineering/{notebooks,configs,scripts}/` held only `.gitkeep` files, and the docs called them "reserved for later work". `CONTRIBUTION.md` said the only data in the repository was the test fixture.

Scope: **folders, README conventions and doc updates only.** No code, scripts or notebooks were added.

## 1. Decisions

| Question | Decision | Made by |
|---|---|---|
| Where does the stable pipeline code live? | A new package under `src/`, **`src/nep_data/`**, not inside `data_engineering/`. It installs with the same `pyproject.toml`, is tested under `tests/`, and runs in CI. This matches CLAUDE.md and the earlier note in spec §5. | Research owner |
| What may committed CSVs and saved notebook outputs contain? | **Aggregates only:** counts, distributions and summary statistics. No code text and no raw developer or user IDs. | Research owner |
| What does the EDA examine? | **Raw coding sequences**, before preprocessing. The EDA sits upstream of data engineering. | Research owner |
| How are the areas organised inside? | One folder per type of file (`notebooks/`, `findings/`, `results/`), linked by a shared `NN_<topic>` prefix. This matches the existing type split. The alternative, one folder per study, was rejected: it leaves nothing to create yet and breaks with the convention. | Builder call |
| Package name | `nep_data`, chosen to match `nep_eval`. | Builder call |
| Where does raw data live? | `/data/` at the repository root (`data/raw/`, `data/processed/`), gitignored. | Builder call |

## 2. Layout

```
eda/                         # new
  README.md                  #   purpose, naming, findings sections, commit rules
  notebooks/  findings/  results/
data_engineering/
  README.md                  #   new: purpose, path from notebook to pipeline, rules
  notebooks/                 #   (existed) comparisons of preprocessing techniques
  findings/  results/        #   new
  configs/  scripts/         #   (existed) pipeline configs and entry points
src/nep_data/                # new: empty placeholder (.gitkeep only)
/data/                       # new .gitignore entry; never committed
```

New empty folders hold a `.gitkeep`: `eda/{notebooks,findings,results}/`, `data_engineering/{findings,results}/` and `src/nep_data/`.

## 3. Conventions recorded in the area READMEs
- **Naming:** `notebooks/NN_<topic>.ipynb` ↔ `findings/NN_<topic>.md` ↔ `results/NN_<topic>_<table>.csv`.
- **Findings sections:** Question · Data read (source, version or checksum, split if any) · Observations · Interpretation · Implications for data engineering. This keeps observation separate from interpretation.
- **Commit rules:** aggregates only, in the CSVs and in saved notebook outputs. Raw and processed data stay in `data/`.
- **Path from notebook to pipeline:** explore a technique in `data_engineering/notebooks/` → once it is stable, move it into `src/nep_data/` as small, tested steps → run it through `data_engineering/scripts/` with a config in `data_engineering/configs/` → write to `data/processed/<version>/` with the evaluation manifest (`dataset_name`, `dataset_version`, `normalization`).
- **Leakage:** each findings file records the data it read. A preprocessing choice made after looking at data that later forms the test split must say so. Techniques are compared on trajectory properties or the validation split, never on test-split model scores.

## 4. Doc changes
- `.gitignore`: added `/data/`.
- `README.md`, "Repository layout": added `src/nep_data/`, `eda/`, `data_engineering/` and `data/`. `scripts/` stays reserved.
- `CONTRIBUTION.md`:
  - "Where code belongs": new rows for `src/nep_data/`, `eda/` and `data_engineering/`. The `notebooks/` row now says "Evaluation orchestration".
  - "Notebooks": the rule to re-run notebooks on the CI fixture now applies only to `notebooks/`. Notebooks in `eda/` and `data_engineering/` run on real data. They are re-run top to bottom before committing, and their outputs are checked for aggregates only.
  - "Data and outputs": raw and processed data live in `data/`. Aggregate CSVs in `eda/results/` and `data_engineering/results/` may be committed.

## Verification (2026-12-01)
- **Ignore rule bug caught:** the first version of the rule, `data/`, matched *every* folder named `data`. `git check-ignore` showed that a new file under the tracked `tests/unit/data/` would have been silently ignored. The rule was anchored to `/data/`. After that:
  - `data/raw/x.csv` is ignored.
  - `tests/unit/data/new_fixture.jsonl`, `eda/results/x.csv` and `data_engineering/results/x.csv` are not.
- **Changed files:** `git status` lists only the files in sections 2 and 4.
- **Full CI suite:** `uv run pytest -m "not hf"`: **193 passed, 9 deselected**, as before. This includes `test_output_roots_are_gitignored`.
- **Lint:** `ruff check --select F src tests` passes.
- **Import:** `import nep_eval` still works. setuptools package discovery has namespaces enabled by default, so it finds the empty `src/nep_data/` as an empty namespace package. This is harmless, and nothing imports it.

## Intentionally left out
- **No code:** no `src/nep_data/__init__.py`, no modules, notebooks or scripts. No `utils/` module is planned ahead; named, focused modules fit the cohesion rule better.
- **No `eda/configs/`:** add it when the first notebook needs more than a data path.
- **No findings template file:** the required sections are listed in `eda/README.md`.
- **No CI check on committed CSVs:** the aggregates-only rule is enforced by review.
- **No `data/raw/` or `data/processed/` folders:** `data/` is gitignored, so they can't be committed.
- **No split policy:** the raw EDA probably runs before splits are assigned. The READMEs only ask for the data read to be recorded.
- **Not changed:** `CLAUDE.md`, whose "Repository Structure" section still lists only the top-level folders, and the iteration-1 spec, which is a historical record.

# Data engineering

This area turns the raw coding sequences into **normalized trajectories** that meet the evaluation data contract (spec §6 of the [iteration 1 design](../docs/superpowers/specs/2026-11-29-nep-eval-iteration1-design.md)). Those trajectories must load with `nep_eval.data` without further cleaning.

## Layout

| Location | Contents |
|---|---|
| `notebooks/` | `NN_<topic>.ipynb`: in-depth, trajectory-level comparisons of preprocessing and normalisation techniques. |
| `findings/` | `NN_<topic>.md`: the written findings of the notebook with the same prefix. |
| `results/` | `NN_<topic>_<table>.csv`: small aggregate tables produced by that notebook. |
| `configs/` | YAML configs for runs of the stable pipeline. |
| `scripts/` | Entry points that run the stable pipeline from a config. |
| `../src/nep_data/` | The stable transformation code, as a package with unit tests under `tests/unit/`. |

Naming, the sections of a findings file and the commit rules (aggregates only, in CSVs and notebook outputs) are the same as in [`eda/README.md`](../eda/README.md).

## From notebook to pipeline

1. Explore and compare a technique in `notebooks/`, and write up what it does to the trajectories in `findings/`.
2. Once the technique is chosen and stable, move it into `src/nep_data/` as small, composable, tested steps.
3. Run it through a script in `scripts/` with a config in `configs/`.
4. Write the output to `data/processed/<version>/` (gitignored), with the manifest that evaluation expects: `dataset_name`, `dataset_version` and `normalization`.

## Rules

- Raw input is read from `data/raw/`. Nothing under `data/` is committed.
- Compare techniques on properties of the resulting trajectories, or on the validation split. Never choose a technique by its model scores on the test split.
- Every normalisation, filtering or down-sampling rule is documented and versioned, because it changes the dataset that evaluation sees.

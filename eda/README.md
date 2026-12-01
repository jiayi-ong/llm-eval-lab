# EDA and data validation

This area explores and validates the **raw coding sequences**, before any preprocessing. Its findings decide which preprocessing and normalisation techniques [`data_engineering/`](../data_engineering/README.md) tries. Everything here is committed so the analysis can be read and checked by others.

## Layout

| Folder | Contents |
|---|---|
| `notebooks/` | `NN_<topic>.ipynb`: one exploratory or validation step per notebook, committed with its outputs. |
| `findings/` | `NN_<topic>.md`: the written findings of the notebook with the same prefix. |
| `results/` | `NN_<topic>_<table>.csv`: small aggregate tables produced by that notebook. |

The shared `NN_<topic>` prefix links a notebook to its findings and tables. Read `findings/` in order for the full record of the EDA.

## Findings files

Each findings file has these sections, so that what was observed stays separate from what it is taken to mean:

1. **Question**: what the notebook set out to check.
2. **Data read**: the source, its version or checksum, and the split if splits exist.
3. **Observations**: what the data shows, with the numbers.
4. **Interpretation**: what we think the observations mean, and how sure we are.
5. **Implications for data engineering**: what preprocessing choices this supports or rules out.

## What may be committed

- **Aggregates only**: counts, distributions and summary statistics. This applies to the CSVs in `results/` **and to the saved notebook outputs**. No code text and no raw developer or user IDs.
- Raw data stays in `data/raw/` at the repository root. `data/` is gitignored and is never committed.

## Rules

- Each notebook runs top to bottom from a fresh kernel, using only the files it declares.
- When a validation check or transformation becomes stable and is reused, move it into `src/nep_data/` with unit tests, and call it from the notebook.
- Record in the findings which data each notebook read. The raw data may later be split into train, validation and test. A preprocessing choice that was made after looking at data now in the test split must say so.

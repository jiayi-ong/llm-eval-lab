"""End-to-end tests: inference -> scoring -> analysis on the CI fixture (spec section 11).

Every expected value is read from tests/fixtures/expected_scores.yaml, which was
derived by hand in tests/fixtures/expected_scores_derivation.md. No expected value
is computed with package code. Package functions are only used to produce the
actual values that are compared with the hand values.
"""

import dataclasses
from fractions import Fraction
from pathlib import Path

import pandas as pd
import pytest
import yaml

from nep_eval.analysis.bootstrap import check_clusters, draw_resamples
from nep_eval.analysis.comparisons import comparison_table
from nep_eval.analysis.conditions import check_comparable, load_condition
from nep_eval.analysis.pairing import exact_context_ids
from nep_eval.analysis.scores import score_table
from nep_eval.analysis.specs import metric_specs
from nep_eval.config import AnalysisConfig, InferenceConfig, ScoringConfig, load_config
from nep_eval.inference.main import run_inference
from nep_eval.inference.run_dir import prepare_run
from nep_eval.inference.work import remaining_work
from nep_eval.inference.worker import run_worker
from nep_eval.metrics.edit_f1 import pooled_edit
from nep_eval.scoring.main import run_scoring
from nep_eval.store import read_jsonl, read_observations

REPO = Path(__file__).resolve().parents[2]
CI_CONFIGS = REPO / "configs" / "ci"
FIXTURES = REPO / "tests" / "fixtures"
FRACTION_FIELDS = {"match_credit", "jaccard"}
N_REPLICATES = 50  # n_replicates in configs/ci/analysis.yaml
N_CLUSTERS = 3  # developers d1, d2 and d3 in the fixture
N_SCHEDULED = 18  # scheduled examples per condition in the fixture
# Columns that legitimately differ between an uninterrupted and a resumed run.
# attempts is run-specific: the raise row's batch-mate (failed once with it) depends on post-resume batching.
RUN_SPECIFIC_COLUMNS = ["segment_id", "worker_id", "batch_id", "batch_size",
                        "batch_latency_s", "batch_duration_s", "attempts"]


def load_expected() -> dict:
    """Reads the hand-derived expected values."""
    return yaml.safe_load((FIXTURES / "expected_scores.yaml").read_text(encoding="utf-8"))


def exact(value: str | int) -> float:
    """Converts a hand-written fraction such as "8/10" to a float."""
    return float(Fraction(str(value)))


def inference_config(name: str, output_root: Path) -> InferenceConfig:
    """Loads a CI inference config with fixture paths made absolute and output under output_root."""
    config = load_config(CI_CONFIGS / f"{name}.yaml", InferenceConfig)
    assert config.model.dummy_outputs_path is not None
    model = dataclasses.replace(config.model,
                                dummy_outputs_path=str(REPO / config.model.dummy_outputs_path))
    return dataclasses.replace(config, dataset_path=str(REPO / config.dataset_path),
                               manifest_path=str(REPO / config.manifest_path),
                               output_root=str(output_root), model=model)


def scoring_config(name: str, output_root: Path) -> ScoringConfig:
    """Loads a CI scoring config; its run_dir is moved under output_root, keeping the run name."""
    config = load_config(CI_CONFIGS / f"{name}.yaml", ScoringConfig)
    return dataclasses.replace(config, dataset_path=str(REPO / config.dataset_path),
                               output_root=str(output_root),
                               run_dir=str(output_root / "runs" / Path(config.run_dir).name))


def analysis_config(output_root: Path) -> AnalysisConfig:
    """Loads the CI analysis config; processed_dirs are moved under output_root, keeping their names."""
    config = load_config(CI_CONFIGS / "analysis.yaml", AnalysisConfig)
    processed = [str(output_root / "processed" / Path(p).name) for p in config.processed_dirs]
    return dataclasses.replace(config, output_root=str(output_root), processed_dirs=processed)


def analyse(config: AnalysisConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs the steps of notebooks/03_analysis.ipynb up to the score and comparison tables.

    These are the notebook's cells 2 to 6: load, check comparability, draw the
    shared resamples, then build both tables.
    """
    loaded = [load_condition(processed) for processed in config.processed_dirs]
    check_comparable(loaded)
    conditions = {condition.condition_id: condition.examples for condition in loaded}
    first = loaded[0].examples
    check_clusters(first, config.cluster_unit)
    clusters = sorted(set(first[config.cluster_unit].astype(str)))
    resamples = draw_resamples(clusters, config.n_replicates, config.bootstrap_seed)
    specs = metric_specs(loaded[0].em_horizons)
    shared = (specs, config.cluster_unit, resamples, config.confidence,
              config.max_undefined_replicate_share, len(clusters))
    return (score_table(conditions, *shared),
            comparison_table(conditions, config.comparisons, *shared))


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Runs both cap runs, the three scorings and the analysis once for this module.

    Returns the output root and processed directories (Paths), and the score
    and comparison tables (DataFrames).
    """
    root = tmp_path_factory.mktemp("ci")
    run_inference(inference_config("inference_cap1", root))
    run_inference(inference_config("inference_cap3", root))
    paths: dict = {"root": root}
    for name in ("cap1", "cap3", "baseline"):
        paths[name] = run_scoring(scoring_config(f"scoring_{name}", root))
    paths["score_table"], paths["comparisons"] = analyse(analysis_config(root))
    return paths


def check_examples(examples: pd.DataFrame, expected: dict[str, dict]) -> None:
    """Compares every expected per-example field with the examples table."""
    assert sorted(examples["example_id"]) == sorted(expected)
    rows = examples.set_index("example_id")
    for example_id, fields in expected.items():
        for field, want in fields.items():
            got = rows.loc[example_id, field]
            where = f"{example_id} {field}: got {got!r}, want {want!r}"
            if want is None:
                assert pd.isna(got), where
            elif field in FRACTION_FIELDS:
                assert got == pytest.approx(exact(want), abs=1e-12), where
            else:
                assert got == want, where


def check_pooled(score_table: pd.DataFrame, examples: pd.DataFrame, condition: str,
                 expected: dict) -> None:
    """Compares the pooled values, their counts and the population counts of one condition.

    The estimate, n_eligible and population counts come from the score table.
    The numerator and denominator are not in the score table, so they are read
    from the pooled functions applied to the saved examples table.
    """
    table = score_table[score_table["condition_id"] == condition].set_index("metric")
    specs = metric_specs([1, 2])
    assert sorted(expected["pooled"]) == sorted(spec.key for spec in specs)
    names = [name for group in expected["pooled"].values() for name in group]
    assert sorted(table.index) == sorted(names)

    for spec in specs:
        computed = spec.fn(examples)
        assert sorted(computed) == sorted(expected["pooled"][spec.key])
        for name, want in expected["pooled"][spec.key].items():
            row = table.loc[name]
            where = f"{condition} {name}"
            assert row["n_eligible"] == want["n_eligible"], where
            assert computed[name].numerator == pytest.approx(exact(want["numerator"]), abs=1e-12), where
            assert computed[name].denominator == pytest.approx(exact(want["denominator"]), abs=1e-12), where
            if want["value"] is None:
                assert pd.isna(row["estimate"]), where
                assert row["status"] == "unavailable", where
                assert want["reason"] in row["reason"], where
            else:
                assert row["estimate"] == pytest.approx(exact(want["value"]), abs=1e-12), where
                assert row["status"] in ("ok", "unavailable"), where
            # Bootstrap bounds are not hand-computable; only their bookkeeping is checked.
            assert row["n_replicates"] == N_REPLICATES, where
            assert row["n_clusters"] == N_CLUSTERS, where
            assert 0 <= row["n_undefined"] <= N_REPLICATES, where

    for key, want in expected["population_counts"].items():
        values = table[key].tolist()
        assert values == pytest.approx([exact(want)] * len(values), abs=1e-12), f"{condition} {key}"


def test_end_to_end_cap3(pipeline: dict) -> None:
    """Per-example fields, pooled values and counts of cap3 equal the hand values."""
    expected = load_expected()
    examples = pd.read_parquet(pipeline["cap3"] / "examples.parquet")
    check_examples(examples, expected["conditions"]["cap3"]["examples"])
    check_pooled(pipeline["score_table"], examples, "cap3", expected["conditions"]["cap3"])

    # Edit metric on hand-picked subsets: a wrong edit alone gives F1 = 0 with
    # nonzero denominators, and removing rows with no blocks on either side
    # leaves pooled F1 unchanged.
    for subset in expected["edit_subsets"].values():
        rows = examples[examples["example_id"].isin(subset["example_ids"]).to_numpy(dtype=bool)]
        assert len(rows) == len(subset["example_ids"])
        pooled = pooled_edit(rows)
        for name, want in subset["pooled"].items():
            assert pooled[name].numerator == pytest.approx(exact(want["numerator"]), abs=1e-12), name
            assert pooled[name].denominator == pytest.approx(exact(want["denominator"]), abs=1e-12), name
            assert pooled[name].value == pytest.approx(exact(want["value"]), abs=1e-12), name


def test_baseline_pooled(pipeline: dict) -> None:
    """The no-change baseline's pooled values and counts equal the hand values."""
    expected = load_expected()
    examples = pd.read_parquet(pipeline["baseline"] / "examples.parquet")
    check_pooled(pipeline["score_table"], examples, "no_change", expected["conditions"]["no_change"])


def test_cap1_vs_cap3_exact_ids(pipeline: dict) -> None:
    """Exact-context IDs equal the hand set; the comparison table has one row per metric per comparison."""
    expected = load_expected()
    cap1 = pd.read_parquet(pipeline["cap1"] / "examples.parquet")
    cap3 = pd.read_parquet(pipeline["cap3"] / "examples.parquet")
    assert exact_context_ids(cap3, cap1) == set(expected["exact_context_ids"]["cap1_vs_cap3"])

    comparisons = pipeline["comparisons"]
    names = sorted(name for group in expected["conditions"]["cap3"]["pooled"].values() for name in group)
    configured = [c.name for c in analysis_config(pipeline["root"]).comparisons]
    assert sorted(comparisons["comparison"].unique()) == sorted(configured)
    for name in configured:
        assert sorted(comparisons[comparisons["comparison"] == name]["metric"]) == names, name

    # Base and common eligible populations of the exact comparison, per metric name.
    want = expected["exact_comparison_populations"]
    exact_rows = comparisons[comparisons["context_match"] == "exact"].set_index("metric")
    assert sorted(exact_rows.index) == sorted(want) == names
    for name, populations in want.items():
        # Consistency of the hand values themselves: the filter keeps exactly the exact IDs.
        assert populations["exact_filter"] == N_SCHEDULED - len(expected["exact_context_ids"]["cap1_vs_cap3"])
        row = exact_rows.loc[name]
        assert row["n_base"] == populations["n_base"], name
        assert row["n_common_eligible"] == populations["n_common_eligible"], name
        assert row["n_excluded_exact_filter"] == populations["exact_filter"], name
        assert row["n_excluded_not_valid_a"] == populations["not_valid_a"], name
        assert row["n_excluded_not_valid_b"] == populations["not_valid_b"], name
        assert row["n_excluded_ineligible"] == populations["ineligible"], name

    # cap1 and cap3 parse the same dummy outputs, so every available difference is exactly 0.
    available = comparisons["estimate_diff"].dropna()
    assert len(available) > 0
    assert (available == 0.0).all()


def test_resume_equivalence(tmp_path: Path) -> None:
    """An interrupted and resumed cap3 run scores the same as an uninterrupted one."""
    full_root = tmp_path / "full"
    resumed_root = tmp_path / "resumed"
    run_inference(inference_config("inference_cap3", full_root))

    config = inference_config("inference_cap3", resumed_root)
    run_dir, schedule, segment_id = prepare_run(config)
    first_three = remaining_work(schedule, [], config.max_attempts)[:3]
    run_worker(config, run_dir, first_three, segment_id, 0, "cpu")
    with (run_dir / "observations" / "seg000-w00.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"exa')  # an interrupted write
    run_inference(config)

    segments, _ = read_jsonl(run_dir / "segments.jsonl")
    assert len(segments) == 2
    assert segments[1]["truncated_files"] == ["seg000-w00.jsonl"]
    records, _ = read_observations(run_dir / "observations")
    first_keys = {(example_id, candidate) for example_id, candidate, _ in first_three}
    resumed_first = [r["segment_id"] for r in records if (r["example_id"], r["candidate_index"]) in first_keys]
    assert resumed_first == [0, 0, 0]  # completed work was not regenerated

    tables = []
    for root in (full_root, resumed_root):
        processed = run_scoring(scoring_config("scoring_cap3", root))
        table = pd.read_parquet(processed / "examples.parquet").drop(columns=RUN_SPECIFIC_COLUMNS)
        tables.append(table.sort_values("example_id").reset_index(drop=True))
    pd.testing.assert_frame_equal(tables[0], tables[1])


def test_cross_condition_population_mismatch_raises(pipeline: dict, tmp_path: Path) -> None:
    """Analysis refuses to compare cap3 with a run whose dataset lacks one trajectory."""
    lines = (FIXTURES / "trajectories.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    kept = [line for line in lines if '"trajectory_id": "t6"' not in line]
    assert len(kept) == len(lines) - 1
    reduced = tmp_path / "reduced.jsonl"
    reduced.write_text("".join(kept), encoding="utf-8")

    config = dataclasses.replace(inference_config("inference_cap3", tmp_path), dataset_path=str(reduced),
                                 run_id="ci_cap3_reduced", condition_id="cap3_reduced")
    run_dir = run_inference(config)
    scoring = dataclasses.replace(scoring_config("scoring_cap3", tmp_path), dataset_path=str(reduced),
                                  run_dir=str(run_dir), processing_id="ci_cap3_reduced")
    reduced_processed = run_scoring(scoring)

    loaded = [load_condition(str(pipeline["cap3"])), load_condition(str(reduced_processed))]
    with pytest.raises(ValueError, match="different schedules"):
        check_comparable(loaded)


@pytest.mark.parametrize("family, cls", [("inference", InferenceConfig), ("scoring", ScoringConfig),
                                         ("analysis", AnalysisConfig)])
def test_example_configs_load(family: str, cls: type) -> None:
    """The example configs for real runs load into their dataclasses."""
    load_config(REPO / "configs" / family / "example.yaml", cls)


def test_output_roots_are_gitignored() -> None:
    """The top folder of every config's output_root is listed in .gitignore."""
    ignored = (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
    for path in sorted((REPO / "configs").rglob("*.yaml")):
        output_root = yaml.safe_load(path.read_text(encoding="utf-8"))["output_root"]
        assert f"{Path(output_root).parts[0]}/" in ignored, path

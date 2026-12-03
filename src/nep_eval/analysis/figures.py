"""Histogram figures of the analysis (spec 9 "Outputs")."""

from pathlib import Path

import numpy as np
import pandas as pd


def write_histogram(
    layers: dict[str, np.ndarray], xlabel: str, empty_text: str, path: Path
) -> None:
    """Writes one histogram PNG with one layer per condition and shared bin edges.

    Shared edges make the layers comparable. With no data at all, the figure
    holds only empty_text, so the file always exists.
    """
    # A bare Figure is not registered with pyplot, so no global backend is
    # switched and nothing needs closing; savefig picks a file canvas itself.
    from matplotlib.figure import Figure

    fig = Figure(figsize=(6, 4))
    ax = fig.subplots()
    layers = {name: values for name, values in layers.items() if len(values) > 0}
    if layers:
        edges = np.histogram_bin_edges(np.concatenate(list(layers.values())), bins=20)
        for name, values in layers.items():
            ax.hist(values, bins=edges, alpha=0.5, label=name)
        ax.legend()
    else:
        ax.text(0.5, 0.5, empty_text, ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    fig.savefig(path)


def batch_latencies(examples: pd.DataFrame) -> np.ndarray:
    """Returns batch_latency_s once per (segment_id, worker_id, batch_id), baseline excluded."""
    keep = ((examples["generation_status"] != "baseline").to_numpy(dtype=bool)
            & examples["batch_latency_s"].notna().to_numpy(dtype=bool))
    batches = examples[keep].drop_duplicates(["segment_id", "worker_id", "batch_id"])
    return batches["batch_latency_s"].to_numpy(dtype=float)


def write_stability_figure(
    diagnostics: pd.DataFrame, path: Path, source_label: str = "Evaluation run"
) -> None:
    """Plots immediate and stable edit F1 on each condition's same k=2 population."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, max(3, 1.2 * len(diagnostics) + 1)))
    ax = fig.subplots()
    names = diagnostics["condition_id"].astype(str).tolist()
    positions = np.arange(len(names))
    immediate = diagnostics["immediate_edit_f1_same_population"].fillna(0).to_numpy(dtype=float)
    stable = diagnostics["stable_f1_h2"].fillna(0).to_numpy(dtype=float)
    ax.barh(positions - 0.18, immediate, height=0.32, label="Immediate edit F1", color="#93a9bd")
    ax.barh(positions + 0.18, stable, height=0.32, label="Stable edit F1 (k=2)", color="#246c9a")
    ax.set_yticks(positions, names)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Pooled micro-F1 on the same observed, valid anchors")
    ax.set_title(f"Metric 6: next edits that persist  |  {source_label}")
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    for i, row in diagnostics.reset_index(drop=True).iterrows():
        ax.text(max(immediate[i] + 0.01, 0.01), i - 0.18, f"{immediate[i]:.1%}",
                ha="left", va="center", fontsize=9)
        ax.text(max(stable[i] + 0.01, 0.01), i + 0.18, f"{stable[i]:.1%}",
                ha="left", va="center", fontsize=9)
        ax.text(0.99, i, f"n={int(row['eligible_h2'])}, stable refs="
                f"{int(row['stable_reference_blocks'])}/{int(row['immediate_reference_blocks'])}",
                ha="right", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)

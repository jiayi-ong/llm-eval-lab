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

"""Generator backends and the factory that builds them from config."""

from pathlib import Path

from nep_eval.config import ModelConfig
from nep_eval.generators.base import Generator
from nep_eval.generators.dummy import DummyGenerator


def build_generator(model: ModelConfig, device: str) -> Generator:
    """Build the generator named by model.backend for the given device."""
    if model.backend == "dummy":
        if device != "cpu":
            raise ValueError(f"The dummy backend only runs on cpu, got {device!r}")
        if model.dummy_outputs_path is None:
            raise ValueError("The dummy backend needs model.dummy_outputs_path")
        return DummyGenerator(Path(model.dummy_outputs_path))
    if model.backend == "hf_causal":
        # Imported lazily so torch is only needed when this backend is used.
        from nep_eval.generators.hf_causal import HFCausalGenerator

        return HFCausalGenerator(model, device)
    raise ValueError(f"Unknown backend: {model.backend!r}")

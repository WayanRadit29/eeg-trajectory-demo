"""GUI-independent contracts shared by future replay and ONNX decoders."""

from dataclasses import dataclass
from typing import Protocol

from trajdemo.bundle.schema import FloatArray, IndexArray, TrialMetadata, ValidArray


@dataclass(frozen=True, kw_only=True)
class StepOutput:
    """One completed patch in dataset coordinates, with the batch axis removed.

    t_index (20,) contains absolute trial indices. pred_xyz (20,3) is in meters.
    valid (20,) masks unavailable rows. sigma_xyz (20,3) is standard deviation.
    phase is the patch-end value. Other auxiliaries have shapes (5,), (3,), (3,).
    All auxiliary fields are optional, including phase and uncertainty.
    """

    t_index: IndexArray
    pred_xyz: FloatArray
    valid: ValidArray
    latency_ms: float
    sigma_xyz: FloatArray | None = None
    phase: float | None = None
    phase_class_probs: FloatArray | None = None
    mixture_weights: FloatArray | None = None
    amplitude: FloatArray | None = None


class DecoderSession(Protocol):
    """An already configured trial/model session, with private sequential state.

    reset starts at absolute sample zero. Each successful step advances by 20.
    Inputs have shapes (32,20) and (2,20), float32, preprocessed by research.
    A step failure requires reset before reuse. See docs/interface-contract.md.
    """

    def reset(self, trial_meta: TrialMetadata) -> None:
        """Reset private state for the configured trial, including its history."""
        ...

    def step(self, eeg_patch: FloatArray, ocular_patch: FloatArray) -> StepOutput:
        """Process the next full patch and return its absolute indices and outputs."""
        ...

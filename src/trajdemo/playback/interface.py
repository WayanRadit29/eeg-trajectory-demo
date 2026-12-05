"""Playback API and signal payloads, without Qt or clock implementations."""

from dataclasses import dataclass
from typing import Literal, Protocol

from trajdemo.bundle.schema import ModelMetadata, TrialData
from trajdemo.inference.session import StepOutput

type PlaybackMode = Literal["live", "replay"]


@dataclass(frozen=True, kw_only=True)
class PatchRequest:
    """patch_ready payload. Patch k covers [20*k,20*(k+1)) in this generation."""

    generation: int
    patch_index: int


@dataclass(frozen=True, kw_only=True)
class StepResult:
    """Worker completion envelope. Old generations must be discarded."""

    generation: int
    output: StepOutput


@dataclass(frozen=True, kw_only=True)
class PlaybackSnapshot:
    """UI state. current_sample is a cursor in [0,T], with T an end sentinel.

    inference_end is the exclusive end of the completed sequential prefix.
    Rendering may use a fractional position locally, subject to the same cutoff.
    """

    generation: int
    trial_id: str
    model_id: str
    mode: PlaybackMode
    current_sample: int
    total_samples: int
    inference_end: int
    speed: float
    playing: bool
    seeking: bool
    lagging: bool


class PlaybackController(Protocol):
    """Proposed core-facing API. Future Qt signals are listed in the interface doc."""

    @property
    def snapshot(self) -> PlaybackSnapshot:
        """Return the latest authoritative playback state."""
        ...

    def load_trial(self, trial: TrialData, model: ModelMetadata, mode: PlaybackMode) -> None:
        """Select a trial/model and reset to sample zero, paused."""
        ...

    def play(self) -> None:
        """Resume forward playback at the selected speed."""
        ...

    def pause(self) -> None:
        """Freeze playback while any in-flight patch completes."""
        ...

    def restart(self) -> None:
        """Reset the session and cursor to zero, paused, in a new generation."""
        ...

    def step(self) -> None:
        """Pause and advance to the next patch boundary after processing it."""
        ...

    def seek(self, sample_index: int) -> None:
        """Seek to an integer cursor in [0,T], then remain paused."""
        ...

    def set_speed(self, speed: float) -> None:
        """Select 0.25, 0.5, 1, 2, or 4 times recorded speed."""
        ...

    def accept_output(self, result: StepResult) -> None:
        """Accept the next patch of the active generation and release backpressure."""
        ...

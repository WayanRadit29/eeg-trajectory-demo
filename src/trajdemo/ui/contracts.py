"""Typed panel inputs, independent of the future GUI framework."""

from dataclasses import dataclass
from typing import Protocol

from trajdemo.bundle.schema import BundleMetadata, EventMarker, FloatArray, TrialMetadata
from trajdemo.inference.session import StepOutput
from trajdemo.playback.interface import PlaybackSnapshot


@dataclass(frozen=True, kw_only=True)
class EEGFrame:
    """A visible slice [start_sample,stop_sample), ending at or before the cursor.

    eeg_display is (C,N) in uV, selected names follow row order. ocular_model
    is (2,N) in the manifest's ocular_model units and labeled ocular proxy.
    Events are visible-window markers already reached by playback.
    """

    start_sample: int
    stop_sample: int
    current_sample: int
    fs: int
    channels: tuple[str, ...]
    ocular_channels: tuple[str, ...]
    ocular_units: str
    eeg_display: FloatArray
    ocular_model: FloatArray
    events: tuple[EventMarker, ...]
    active_patch: tuple[int, int] | None = None


class EEGPanel(Protocol):
    """Receives prepared display slices. Channel selection is a UI request."""

    def update(self, frame: EEGFrame) -> None:
        """Render the supplied slice and cursor."""
        ...


class TransportBar(Protocol):
    """Receives metadata and snapshots, emits requests listed in the interface doc."""

    def set_bundle(self, metadata: BundleMetadata) -> None:
        """Populate trial and model choices from the manifest."""
        ...

    def update(self, snapshot: PlaybackSnapshot) -> None:
        """Reflect controller state without advancing it."""
        ...


class StatePanel(Protocol):
    """Receives only completed, display-eligible patch summaries."""

    def set_bundle(self, metadata: BundleMetadata) -> None:
        """Set phase-class labels, units, and available model metadata."""
        ...

    def reset(self, trial_meta: TrialMetadata) -> None:
        """Clear plots and metrics on trial or generation changes."""
        ...

    def update(self, output: StepOutput) -> None:
        """Append one eligible patch summary, hiding unsupported auxiliary fields."""
        ...

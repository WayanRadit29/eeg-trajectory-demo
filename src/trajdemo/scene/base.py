"""Data-only scene interface shared by future robot arm and drone scenes."""

from dataclasses import dataclass
from typing import Protocol

from trajdemo.bundle.schema import EventMarker, FloatArray


@dataclass(frozen=True, kw_only=True)
class SceneFrame:
    """One display target in dataset meters before the shared scene transform.

    Coordinate and sigma vectors have shape (3,). None denotes unavailable output.
    Events contain only markers at or before sample_index. T is never a data index.
    """

    sample_index: int
    true_xyz: FloatArray
    pred_xyz: FloatArray | None
    sigma: FloatArray | None = None
    phase: float | None = None
    phase_class_probs: FloatArray | None = None
    events: tuple[EventMarker, ...] = ()


class Scene(Protocol):
    """RobotArmScene and DroneSwarmScene implement this shared target interface."""

    def build(self, plotter: object) -> None:
        """Build on the caller-owned future PyVista plotter."""
        ...

    def update(self, frame: SceneFrame) -> None:
        """Apply a frame. Equivalent to forwarding its fields to set_target."""
        ...

    def set_target(
        self,
        true_xyz: FloatArray,
        pred_xyz: FloatArray | None,
        sigma: FloatArray | None,
        phase: float | None,
        events: tuple[EventMarker, ...],
        *,
        sample_index: int,
        phase_class_probs: FloatArray | None = None,
    ) -> None:
        """Set the current target using the technical concept's public method."""
        ...

    def reset(self) -> None:
        """Clear scene-local animation and trails."""
        ...

    def set_options(self, **opts: object) -> None:
        """Apply display options such as ghost visibility and trail duration."""
        ...

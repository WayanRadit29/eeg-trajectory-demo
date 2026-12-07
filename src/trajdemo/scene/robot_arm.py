"""Two-link robot arm scene tracking ground truth and prediction targets.

Implements the shared Scene protocol. The arm yaws toward each target and the
two-link IK puts both joints in view; ground truth and prediction use separate
arm instances so both are visible synchronously.
"""

import numpy as np
import pyqtgraph.opengl as gl

from trajdemo.bundle.schema import EventMarker, FloatArray
from trajdemo.scene.base import SceneFrame
from trajdemo.scene.ik import two_link_ik

TRUE_COLOR = (0.10, 0.70, 0.20, 1.0)
PRED_COLOR = (1.00, 0.50, 0.00, 1.0)
BASE_COLOR = (0.60, 0.60, 0.65, 1.0)
UPPER_LENGTH = 0.12
FOREARM_LENGTH = 0.11


class _Arm:
    """Line and joint items for one two-link arm."""

    def __init__(self, widget: gl.GLViewWidget, color: tuple[float, float, float, float]) -> None:
        self.upper = gl.GLLinePlotItem(color=color, width=6, antialias=True)
        self.forearm = gl.GLLinePlotItem(color=color, width=6, antialias=True)
        self.joints = gl.GLScatterPlotItem(color=color, size=9)
        for item in (self.upper, self.forearm, self.joints):
            widget.addItem(item)
        self.hide()

    def set_pose(self, elbow: np.ndarray, effector: np.ndarray) -> None:
        origin = np.zeros(3, dtype=np.float32)
        self.upper.setData(pos=np.array([origin, elbow], dtype=np.float32))
        self.forearm.setData(pos=np.array([elbow, effector], dtype=np.float32))
        self.joints.setData(pos=np.array([elbow, effector], dtype=np.float32))

    def hide(self) -> None:
        empty = np.zeros((0, 3), dtype=np.float32)
        self.upper.setData(pos=empty)
        self.forearm.setData(pos=empty)
        self.joints.setData(pos=empty)


class RobotArmScene:
    """Scene protocol implementation with two arms and a shared base pillar."""

    def __init__(
        self, *, scale: float = 1.0, l1: float = UPPER_LENGTH, l2: float = FOREARM_LENGTH
    ) -> None:
        self._scale = float(scale)
        self._l1 = float(l1) * self._scale
        self._l2 = float(l2) * self._scale
        self._sample_index = 0
        self._phase: float | None = None
        self._options: dict[str, object] = {}

        self.widget = gl.GLViewWidget()
        self.widget.setBackgroundColor((20, 20, 25))
        self.widget.setCameraPosition(distance=0.6, elevation=18, azimuth=-60)
        grid = gl.GLGridItem()
        grid.setSize(x=0.5, y=0.5)
        grid.setSpacing(x=0.05, y=0.05)
        self.widget.addItem(grid)

        pillar = gl.GLLinePlotItem(color=BASE_COLOR, width=10, antialias=True)
        pillar.setData(pos=np.array([[0.0, 0.0, -0.03 * self._scale], [0.0, 0.0, 0.0]], np.float32))
        self.widget.addItem(pillar)

        self._true_arm = _Arm(self.widget, TRUE_COLOR)
        self._pred_arm = _Arm(self.widget, PRED_COLOR)

    def _map(self, vector: FloatArray) -> np.ndarray:
        return np.asarray(vector, dtype=np.float64) * self._scale

    def build(self, plotter: object) -> None:
        """Accept the caller-owned plotter; this scene owns its own widget."""
        self._plotter = plotter

    def update(self, frame: SceneFrame) -> None:
        """Equivalent to forwarding the frame's fields to set_target."""
        self.set_target(
            frame.true_xyz, frame.pred_xyz, frame.sigma, frame.phase, frame.events,
            sample_index=frame.sample_index, phase_class_probs=frame.phase_class_probs,
        )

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
        self._sample_index = int(sample_index)
        self._phase = phase

        elbow, effector = two_link_ik(self._map(true_xyz), self._l1, self._l2)
        self._true_arm.set_pose(elbow, effector)

        if pred_xyz is None:
            self._pred_arm.hide()
        else:
            pred_elbow, pred_effector = two_link_ik(self._map(pred_xyz), self._l1, self._l2)
            self._pred_arm.set_pose(pred_elbow, pred_effector)

    def reset(self) -> None:
        """Clear scene-local animation and trails."""
        self._sample_index = 0
        self._phase = None
        self._true_arm.hide()
        self._pred_arm.hide()

    def set_options(self, **opts: object) -> None:
        """Apply display options such as ghost visibility and trail duration."""
        self._options.update(opts)

    @property
    def sample_index(self) -> int:
        return self._sample_index

    @property
    def phase(self) -> float | None:
        return self._phase
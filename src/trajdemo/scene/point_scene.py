"""Point-based 3D scene implementing the shared scene protocol.

The first milestone shows ground-truth and predicted wrist positions in dataset
meters as points with short trails. Robot arm, inverse kinematics, and drone swarm
build on this file later.
"""

import numpy as np
import pyqtgraph.opengl as gl

from trajdemo.bundle.schema import EventMarker, FloatArray
from trajdemo.scene.base import SceneFrame

TRUE_COLOR = (0.10, 0.70, 0.20, 1.0)
PRED_COLOR = (1.00, 0.50, 0.00, 1.0)


class PointScene3D:
    """One dataset-to-scene transform, applied at the scene boundary."""

    def __init__(self, *, scale: float = 1.0) -> None:
        # Dataset meters -> scene units. Identity until research confirms axes.
        self._scale = float(scale)
        self._sample_index = 0
        self._phase: float | None = None
        self._options: dict[str, object] = {}
        self._true_trail: list[np.ndarray] = []
        self._pred_trail: list[np.ndarray] = []
        self._last_sample: int | None = None

        self.widget = gl.GLViewWidget()
        self.widget.setBackgroundColor((20, 20, 25))
        self.widget.setCameraPosition(distance=0.6, elevation=25, azimuth=-60)
        grid = gl.GLGridItem()
        grid.setSize(x=0.5, y=0.5)
        grid.setSpacing(x=0.05, y=0.05)
        self.widget.addItem(grid)

        self._true_point = gl.GLScatterPlotItem(pos=np.zeros((1, 3), np.float32), color=TRUE_COLOR, size=12)
        self._pred_point = gl.GLScatterPlotItem(pos=np.zeros((1, 3), np.float32), color=PRED_COLOR, size=12)
        self._true_line = gl.GLLinePlotItem(pos=np.zeros((0, 3), np.float32), color=TRUE_COLOR, width=2, mode="line_strip")
        self._pred_line = gl.GLLinePlotItem(pos=np.zeros((0, 3), np.float32), color=PRED_COLOR, width=2, mode="line_strip")
        for item in (self._true_line, self._pred_line, self._true_point, self._pred_point):
            self.widget.addItem(item)
        self.reset()

    def _map(self, vector: FloatArray) -> np.ndarray:
        return np.asarray(vector, dtype=np.float32) * self._scale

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
        repeated = sample_index == self._last_sample
        self._last_sample = int(sample_index)

        truth = self._map(true_xyz)
        self._true_point.setData(pos=truth.reshape(1, 3))
        if repeated and self._true_trail:
            self._true_trail[-1] = truth
        else:
            self._true_trail.append(truth)
        self._true_line.setData(pos=np.asarray(self._true_trail, dtype=np.float32))

        if pred_xyz is None:
            self._pred_point.setData(pos=np.zeros((0, 3), np.float32))
        else:
            prediction = self._map(pred_xyz)
            self._pred_point.setData(pos=prediction.reshape(1, 3))
            if repeated and self._pred_trail:
                self._pred_trail[-1] = prediction
            else:
                self._pred_trail.append(prediction)
            self._pred_line.setData(pos=np.asarray(self._pred_trail, dtype=np.float32))

    def reset(self) -> None:
        """Clear scene-local animation and trails."""
        self._true_trail.clear()
        self._pred_trail.clear()
        self._last_sample = None
        self._sample_index = 0
        self._phase = None
        self._true_point.setData(pos=np.zeros((0, 3), np.float32))
        self._pred_point.setData(pos=np.zeros((0, 3), np.float32))
        self._true_line.setData(pos=np.zeros((0, 3), np.float32))
        self._pred_line.setData(pos=np.zeros((0, 3), np.float32))

    def set_options(self, **opts: object) -> None:
        """Apply display options such as ghost visibility and trail duration."""
        self._options.update(opts)

    @property
    def sample_index(self) -> int:
        return self._sample_index

    @property
    def phase(self) -> float | None:
        return self._phase


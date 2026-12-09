"""Two-link robot arm scene tracking ground truth and prediction targets.

Implements the shared Scene protocol. Links are cylinders, joints are spheres, and
the shared base is a stacked cylinder. The existing two_link_ik solver places the
elbow and effector; the ground-truth arm is a translucent wireframe ghost and the
prediction arm is solid, with matching colour trails. Geometry is Z-up.
"""

import math

import numpy as np
import pyqtgraph.opengl as gl
from pyqtgraph import Transform3D

from trajdemo.bundle.schema import EventMarker, FloatArray
from trajdemo.scene.base import SceneFrame
from trajdemo.scene.ik import two_link_ik
from trajdemo.scene.palette import BACKGROUND, BASE_COLOR, PRED_COLOR, TRUE_COLOR
from trajdemo.scene.primitives import unit_cylinder, unit_sphere

UPPER_LENGTH = 0.12
FOREARM_LENGTH = 0.11
UPPER_RADIUS = 0.014
FOREARM_RADIUS = 0.011
JOINT_RADIUS = 0.021
EFFECTOR_RADIUS = 0.024
MAX_TRAIL = 400


def _cylinder_transform(start: np.ndarray, end: np.ndarray, radius: float) -> Transform3D | None:
    """Transform mapping the unit z-cylinder onto start->end, or None if degenerate."""
    delta = np.asarray(end, np.float64) - np.asarray(start, np.float64)
    length = float(np.linalg.norm(delta))
    if length < 1e-9:
        return None
    direction = delta / length
    cross = np.cross([0.0, 0.0, 1.0], direction)
    sin = float(np.linalg.norm(cross))
    cos = float(direction[2])
    transform = Transform3D()
    transform.translate(float(start[0]), float(start[1]), float(start[2]))
    if sin < 1e-9:
        if cos < 0.0:
            transform.rotate(180.0, 1.0, 0.0, 0.0)
    else:
        axis = cross / sin
        transform.rotate(math.degrees(math.atan2(sin, cos)), *axis)
    transform.scale(float(radius), float(radius), length)
    return transform


def _sphere_transform(center: np.ndarray, radius: float) -> Transform3D:
    transform = Transform3D()
    transform.translate(float(center[0]), float(center[1]), float(center[2]))
    transform.scale(float(radius), float(radius), float(radius))
    return transform


class _Arm:
    """Cylinder links, sphere joints, and effector for one two-link arm."""

    def __init__(
        self, widget: gl.GLViewWidget, color: tuple[float, float, float, float], *, ghost: bool = False
    ) -> None:
        options = {"shader": "shaded", "smooth": True}
        if ghost:
            options.update(glOptions="translucent", drawEdges=True, edgeColor=(*color[:3], 0.4))
            color = (*color[:3], 0.25)
        self.upper = gl.GLMeshItem(meshdata=unit_cylinder(), color=color, **options)
        self.forearm = gl.GLMeshItem(meshdata=unit_cylinder(), color=color, **options)
        self.shoulder = gl.GLMeshItem(meshdata=unit_sphere(), color=color, **options)
        self.elbow = gl.GLMeshItem(meshdata=unit_sphere(), color=color, **options)
        self.effector = gl.GLMeshItem(meshdata=unit_sphere(), color=color, **options)
        for item in (self.upper, self.forearm, self.shoulder, self.elbow, self.effector):
            widget.addItem(item)
        self.hide()

    def set_pose(self, elbow: np.ndarray, effector: np.ndarray) -> None:
        origin = np.zeros(3, dtype=np.float64)
        upper = _cylinder_transform(origin, elbow, UPPER_RADIUS)
        forearm = _cylinder_transform(elbow, effector, FOREARM_RADIUS)
        if upper is None or forearm is None:
            self.hide()
            return
        for item in (self.upper, self.forearm, self.shoulder, self.elbow, self.effector):
            item.show()
        self.upper.setTransform(upper)
        self.forearm.setTransform(forearm)
        self.shoulder.setTransform(_sphere_transform(origin, JOINT_RADIUS))
        self.elbow.setTransform(_sphere_transform(elbow, JOINT_RADIUS * 0.9))
        self.effector.setTransform(_sphere_transform(effector, EFFECTOR_RADIUS))

    def hide(self) -> None:
        for item in (self.upper, self.forearm, self.shoulder, self.elbow, self.effector):
            item.hide()


class RobotArmScene:
    """Scene protocol implementation with a ghost arm, a solid arm, and a shared base."""

    def __init__(
        self, *, scale: float = 1.0, l1: float = UPPER_LENGTH, l2: float = FOREARM_LENGTH
    ) -> None:
        self._scale = float(scale)
        self._l1 = float(l1) * self._scale
        self._l2 = float(l2) * self._scale
        self._sample_index = 0
        self._phase: float | None = None
        self._options: dict[str, object] = {}
        self._last_sample: int | None = None
        self._true_trail: list[np.ndarray] = []
        self._pred_trail: list[np.ndarray] = []

        self.widget = gl.GLViewWidget()
        self.widget.setBackgroundColor(BACKGROUND)
        self.widget.setCameraPosition(distance=0.6, elevation=18, azimuth=-60)
        grid = gl.GLGridItem()
        grid.setSize(x=0.5, y=0.5)
        grid.setSpacing(x=0.05, y=0.05)
        self.widget.addItem(grid)

        base_plate = gl.GLMeshItem(meshdata=unit_cylinder(), color=BASE_COLOR, shader="shaded", smooth=True)
        base_plate.setTransform(_cylinder_transform(
            np.array([0.0, 0.0, -0.02]), np.array([0.0, 0.0, 0.012]), 0.05 * self._scale
        ))
        base_column = gl.GLMeshItem(meshdata=unit_cylinder(), color=BASE_COLOR, shader="shaded", smooth=True)
        base_column.setTransform(_cylinder_transform(
            np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.03]), 0.032 * self._scale
        ))
        self.widget.addItem(base_plate)
        self.widget.addItem(base_column)

        self._true_arm = _Arm(self.widget, TRUE_COLOR, ghost=True)
        self._pred_arm = _Arm(self.widget, PRED_COLOR)
        self._true_line = gl.GLLinePlotItem(color=TRUE_COLOR, width=1, mode="line_strip", antialias=True)
        self._pred_line = gl.GLLinePlotItem(color=PRED_COLOR, width=2, mode="line_strip", antialias=True)
        self._true_point = gl.GLScatterPlotItem(color=TRUE_COLOR, size=10)
        self._pred_point = gl.GLScatterPlotItem(color=PRED_COLOR, size=10)
        for item in (self._true_line, self._pred_line, self._true_point, self._pred_point):
            self.widget.addItem(item)
        self.reset()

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
        sample = int(sample_index)
        self._sample_index = sample
        self._phase = phase

        truth = self._map(true_xyz)
        self._record(self._true_trail, truth, sample)
        self._true_point.setData(pos=truth.reshape(1, 3))
        self._true_line.setData(pos=np.asarray(self._true_trail, dtype=np.float32))

        elbow, effector = two_link_ik(truth, self._l1, self._l2)
        self._true_arm.set_pose(elbow, effector)

        if pred_xyz is None:
            self._pred_arm.hide()
            self._pred_point.setData(pos=np.zeros((0, 3), np.float32))
        else:
            prediction = self._map(pred_xyz)
            self._record(self._pred_trail, prediction, sample)
            self._pred_point.setData(pos=prediction.reshape(1, 3))
            self._pred_line.setData(pos=np.asarray(self._pred_trail, dtype=np.float32))
            pred_elbow, pred_effector = two_link_ik(prediction, self._l1, self._l2)
            self._pred_arm.set_pose(pred_elbow, pred_effector)

        self._last_sample = sample

    def _record(self, trail: list[np.ndarray], point: np.ndarray, sample: int) -> None:
        if trail and self._last_sample == sample:
            trail[-1] = point
        else:
            trail.append(point)
            if len(trail) > MAX_TRAIL:
                del trail[: len(trail) - MAX_TRAIL]

    def reset(self) -> None:
        """Clear scene-local animation and trails."""
        self._sample_index = 0
        self._phase = None
        self._last_sample = None
        self._true_trail.clear()
        self._pred_trail.clear()
        self._true_arm.hide()
        self._pred_arm.hide()
        empty = np.zeros((0, 3), np.float32)
        self._true_line.setData(pos=empty)
        self._pred_line.setData(pos=empty)
        self._true_point.setData(pos=empty)
        self._pred_point.setData(pos=empty)

    def set_options(self, **opts: object) -> None:
        """Apply display options such as ghost visibility and trail duration."""
        self._options.update(opts)

    @property
    def true_target(self) -> np.ndarray | None:
        """Last ground-truth target in scene units, for tests."""
        return None if not self._true_trail else self._true_trail[-1].copy()

    @property
    def sample_index(self) -> int:
        return self._sample_index

    @property
    def phase(self) -> float | None:
        return self._phase

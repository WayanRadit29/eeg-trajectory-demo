"""Drone swarm scene following the predicted wrist target.

Implements the shared Scene protocol. A rigid formation of primitive-geometry
drones tracks the prediction (falling back to ground truth before the first
usable prediction), smoothed with a velocity limit. Ground-truth and predicted
trajectories stay visible as reference trails. Only data present in the current
SceneFrame is used, so playback can never leak future predictions.
"""

import math

import numpy as np
import pyqtgraph.opengl as gl
from pyqtgraph import Transform3D

from trajdemo.bundle.schema import FS, EventMarker, FloatArray
from trajdemo.scene.base import SceneFrame
from trajdemo.scene.palette import (
    BACKGROUND,
    DRONE_COLOR,
    PRED_COLOR,
    ROTOR_COLOR,
    TRUE_COLOR,
)
from trajdemo.scene.primitives import box, cylinder_between, merge, sphere, unit_sphere

DRONE_COUNT = 7
RING_RADIUS = 0.24
MAX_SPEED = 1.0  # scene units per second
SNAP_SAMPLES = 25  # seeking further than this snaps instead of gliding
MAX_TRAIL = 600

_ROTOR_OFFSETS = np.array(
    [[0.055, 0.055, 0.012], [0.055, -0.055, 0.012],
     [-0.055, -0.055, 0.012], [-0.055, 0.055, 0.012]],
    dtype=np.float64,
)
_ROTOR_SCALE = np.array([0.019, 0.019, 0.003], dtype=np.float64)


def _formation_offsets(count: int = DRONE_COUNT, radius: float = RING_RADIUS) -> np.ndarray:
    """One leader plus a fixed ring; offsets never change while flying."""
    offsets = [np.zeros(3)]
    for index in range(count - 1):
        angle = 2.0 * math.pi * index / max(1, count - 1)
        offsets.append([radius * math.cos(angle), radius * math.sin(angle), 0.0])
    return np.asarray(offsets, dtype=np.float64)


def _drone_mesh() -> gl.MeshData:
    """Body, arms, and motor pods merged into one mesh."""
    parts = [box((0.0, 0.0, 0.0), (0.058, 0.039, 0.014))]
    for offset in _ROTOR_OFFSETS:
        parts.append(cylinder_between((0.0, 0.0, 0.003), offset - (0.0, 0.0, 0.009), 0.0045, cols=8))
        parts.append(sphere(offset - (0.0, 0.0, 0.009), 0.008, rows=6, cols=10))
    return merge(*parts)


class _Drone:
    """Primitive drone: merged body mesh plus four spinning-disc rotors."""

    def __init__(self, widget: gl.GLViewWidget, mesh: gl.MeshData, rotor_mesh: gl.MeshData) -> None:
        self.body = gl.GLMeshItem(meshdata=mesh, color=DRONE_COLOR, shader="shaded", smooth=True)
        self.rotors = [
            gl.GLMeshItem(
                meshdata=rotor_mesh, color=ROTOR_COLOR, shader="shaded",
                smooth=True, glOptions="translucent",
            )
            for _ in _ROTOR_OFFSETS
        ]
        for item in (self.body, *self.rotors):
            widget.addItem(item)

    def set_pose(self, center: np.ndarray, yaw_deg: float) -> None:
        transform = Transform3D()
        transform.translate(float(center[0]), float(center[1]), float(center[2]))
        transform.rotate(float(yaw_deg), 0.0, 0.0, 1.0)
        self.body.setTransform(transform)
        for item, offset in zip(self.rotors, _ROTOR_OFFSETS):
            rotor = Transform3D()
            rotor.translate(float(center[0]), float(center[1]), float(center[2]))
            rotor.rotate(float(yaw_deg), 0.0, 0.0, 1.0)
            rotor.translate(float(offset[0]), float(offset[1]), float(offset[2]))
            rotor.scale(float(_ROTOR_SCALE[0]), float(_ROTOR_SCALE[1]), float(_ROTOR_SCALE[2]))
            item.setTransform(rotor)


class DroneSwarmScene:
    """Scene protocol implementation: formation follows the current prediction."""

    def __init__(self, *, scale: float = 1.0, count: int = DRONE_COUNT) -> None:
        self._scale = float(scale)
        self._offsets = _formation_offsets(count)
        self._sample_index = 0
        self._phase: float | None = None
        self._options: dict[str, object] = {}
        self._center: np.ndarray | None = None
        self._last_sample: int | None = None
        self._true_trail: list[np.ndarray] = []
        self._pred_trail: list[np.ndarray] = []

        self.widget = gl.GLViewWidget()
        self.widget.setBackgroundColor(BACKGROUND)
        self.widget.setCameraPosition(distance=1.0, elevation=22, azimuth=-60)
        grid = gl.GLGridItem()
        grid.setSize(x=0.6, y=0.6)
        grid.setSpacing(x=0.05, y=0.05)
        self.widget.addItem(grid)

        mesh = _drone_mesh()
        rotor_mesh = unit_sphere(rows=6, cols=12)
        self._drones = [_Drone(self.widget, mesh, rotor_mesh) for _ in self._offsets]
        self._true_line = gl.GLLinePlotItem(color=TRUE_COLOR, width=3, mode="line_strip", antialias=True)
        self._pred_line = gl.GLLinePlotItem(color=PRED_COLOR, width=3, mode="line_strip", antialias=True)
        self._true_point = gl.GLScatterPlotItem(color=TRUE_COLOR, size=12)
        self._pred_point = gl.GLScatterPlotItem(color=PRED_COLOR, size=12)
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

        prediction = None if pred_xyz is None else self._map(pred_xyz)
        if prediction is None:
            self._pred_point.setData(pos=np.zeros((0, 3), np.float32))
        else:
            self._record(self._pred_trail, prediction, sample)
            self._pred_point.setData(pos=prediction.reshape(1, 3))
            self._pred_line.setData(pos=np.asarray(self._pred_trail, dtype=np.float32))

        goal = truth if prediction is None else prediction
        self._center = self._smooth(goal, sample)
        self._last_sample = sample
        self._place_formation()

    def _record(self, trail: list[np.ndarray], point: np.ndarray, sample: int) -> None:
        if trail and self._last_sample == sample:
            trail[-1] = point
        else:
            trail.append(point)
            if len(trail) > MAX_TRAIL:
                del trail[: len(trail) - MAX_TRAIL]

    def _smooth(self, goal: np.ndarray, sample: int) -> np.ndarray:
        """Glide toward `goal`; snap after seeks, restarts, or large gaps."""
        if self._center is None or self._last_sample is None:
            return goal.copy()
        delta = sample - self._last_sample
        if delta < 0 or delta > SNAP_SAMPLES:
            return goal.copy()
        dt = min(delta / FS, 0.2)
        step = goal - self._center
        distance = float(np.linalg.norm(step))
        if distance < 1e-9:
            return goal.copy()
        allowed = MAX_SPEED * dt
        return self._center + step * min(1.0, allowed / distance)

    def _place_formation(self) -> None:
        assert self._center is not None
        for index, (drone, offset) in enumerate(zip(self._drones, self._offsets)):
            drone.set_pose(self._center + offset, yaw_deg=index * 23.0)

    def reset(self) -> None:
        """Clear scene-local animation and trails."""
        self._sample_index = 0
        self._phase = None
        self._center = None
        self._last_sample = None
        self._true_trail.clear()
        self._pred_trail.clear()
        empty = np.zeros((0, 3), np.float32)
        self._true_point.setData(pos=empty)
        self._pred_point.setData(pos=empty)
        self._true_line.setData(pos=empty)
        self._pred_line.setData(pos=empty)
        # Park the formation at the origin until the first frame arrives.
        self._center = np.zeros(3)
        self._place_formation()

    def set_options(self, **opts: object) -> None:
        """Apply display options such as ghost visibility and trail duration."""
        self._options.update(opts)

    def drone_positions(self) -> np.ndarray:
        """Formation centers in scene units; offsets are rigid."""
        assert self._center is not None
        return self._center + self._offsets

    @property
    def center(self) -> np.ndarray | None:
        return None if self._center is None else self._center.copy()

    @property
    def sample_index(self) -> int:
        return self._sample_index

    @property
    def phase(self) -> float | None:
        return self._phase

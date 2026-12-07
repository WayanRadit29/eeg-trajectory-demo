"""Two-link inverse kinematics for the robot arm scene, in dataset meters."""

import math

import numpy as np
from numpy.typing import NDArray


def two_link_ik(
    target: NDArray[np.floating], l1: float, l2: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (elbow_xyz, effector_xyz) for a two-link arm rooted at the origin.

    The arm yaws toward the target azimuth, then solves the shoulder/elbow in the
    radial-vertical plane with the elbow above the shoulder-effector line. Targets
    beyond the reach clamp to the arm's limit. l1 is the upper link, l2 the forearm.
    """
    target = np.asarray(target, dtype=np.float64).reshape(3)
    if not (l1 > 0 and l2 > 0):
        raise ValueError("link lengths must be positive")
    radius = math.hypot(target[0], target[1])
    planar = np.array([radius, target[2]])
    distance = float(np.linalg.norm(planar))
    reach = l1 + l2
    if distance > reach:
        planar *= reach / distance
        distance = reach

    if distance < 1e-12:
        elbow_planar = np.array([0.0, l1])
    else:
        along = (l1 * l1 - l2 * l2 + distance * distance) / (2 * distance)
        height = math.sqrt(max(0.0, l1 * l1 - along * along))
        mid = planar * (along / distance)
        perpendicular = np.array([-planar[1], planar[0]]) / distance
        elbow_planar = mid + height * perpendicular
        if elbow_planar[1] < mid[1]:
            elbow_planar = mid - height * perpendicular

    yaw = math.atan2(target[1], target[0]) if radius > 1e-12 else 0.0
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)

    def to_xyz(point: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.array([point[0] * cos_yaw, point[0] * sin_yaw, point[1]])

    return to_xyz(elbow_planar), to_xyz(planar)
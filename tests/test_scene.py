"""Robot arm IK, solid scenes, and drone swarm checks."""

import numpy as np

from trajdemo.scene.base import SceneFrame
from trajdemo.scene.drone_swarm import DRONE_COUNT, DroneSwarmScene
from trajdemo.scene.ik import two_link_ik
from trajdemo.scene.robot_arm import RobotArmScene


def _frame(sample: int, true_xyz, pred_xyz=None) -> SceneFrame:
    return SceneFrame(
        sample_index=sample,
        true_xyz=np.asarray(true_xyz, dtype=np.float32),
        pred_xyz=None if pred_xyz is None else np.asarray(pred_xyz, dtype=np.float32),
    )


def test_two_link_ik_reaches_target_and_clamps_beyond_reach():
    l1, l2 = 0.12, 0.11
    target = np.array([0.10, 0.02, 0.05])
    elbow, effector = two_link_ik(target, l1, l2)
    np.testing.assert_allclose(np.linalg.norm(elbow), l1)
    np.testing.assert_allclose(np.linalg.norm(effector - elbow), l2)
    np.testing.assert_allclose(effector, target)

    _, stretched = two_link_ik(np.array([1.0, 0.0, 0.0]), l1, l2)
    np.testing.assert_allclose(np.linalg.norm(stretched), l1 + l2)


def test_two_link_ik_yaws_toward_target():
    elbow, effector = two_link_ik(np.array([0.0, 0.1, 0.0]), 0.12, 0.11)
    np.testing.assert_allclose(effector, [0.0, 0.1, 0.0], atol=1e-9)
    np.testing.assert_allclose(elbow[0], 0.0, atol=1e-9)
    assert elbow[1] >= 0.0


def test_robot_arm_scene_tracks_target(qtbot):
    scene = RobotArmScene()
    qtbot.addWidget(scene.widget)
    scene.update(_frame(5, np.array([0.05, 0.02, 0.04])))
    assert scene.sample_index == 5
    np.testing.assert_allclose(scene.true_target, [0.05, 0.02, 0.04], atol=1e-6)
    scene.reset()
    assert scene.sample_index == 0
    assert scene.true_target is None


def test_robot_arm_uses_solid_geometry_and_shows_prediction(qtbot):
    scene = RobotArmScene()
    qtbot.addWidget(scene.widget)
    scene.update(_frame(6, [0.06, 0.01, 0.05], [0.05, 0.02, 0.04]))
    assert scene._true_arm.upper.visible()
    assert scene._pred_arm.upper.visible()
    # The ground-truth arm is a translucent, edge-outlined ghost; prediction is solid.
    assert scene._true_arm.upper.opts["color"][3] < 1
    assert scene._true_arm.upper.opts["drawEdges"] is True
    assert scene._pred_arm.upper.opts["color"][3] == 1
    assert not scene._pred_arm.upper.opts.get("drawEdges")
    scene.update(_frame(7, [0.06, 0.01, 0.05]))
    assert not scene._pred_arm.upper.visible()


def test_drone_swarm_uses_prediction_and_keeps_rigid_formation(qtbot):
    scene = DroneSwarmScene()
    qtbot.addWidget(scene.widget)
    scene.update(_frame(10, [0.02, 0.0, 0.03], [0.04, 0.01, 0.05]))
    first = scene.drone_positions()
    assert first.shape == (DRONE_COUNT, 3)
    # First frame snaps, so the leader sits on the prediction.
    np.testing.assert_allclose(first[0], [0.04, 0.01, 0.05], atol=1e-6)

    scene.update(_frame(11, [0.02, 0.0, 0.03], [0.04, 0.01, 0.05]))
    second = scene.drone_positions()
    np.testing.assert_allclose(second - second[0], first - first[0], atol=1e-6)


def test_drone_swarm_smooths_target_with_velocity_limit(qtbot):
    scene = DroneSwarmScene()
    qtbot.addWidget(scene.widget)
    scene.update(_frame(10, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]))
    scene.update(_frame(11, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]))
    # 10 ms at 1 unit/s: the swarm lags a big jump instead of teleporting.
    assert 0.0 < scene.center[0] < 0.05
    for sample in range(12, 160):
        scene.update(_frame(sample, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]))
    np.testing.assert_allclose(scene.center, [1.0, 0.0, 0.0], atol=1e-3)


def test_drone_swarm_snaps_after_large_seek_and_reset(qtbot):
    scene = DroneSwarmScene()
    qtbot.addWidget(scene.widget)
    scene.update(_frame(10, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]))
    scene.update(_frame(300, [0.2, 0.1, 0.1], [0.2, 0.1, 0.1]))
    np.testing.assert_allclose(scene.center, [0.2, 0.1, 0.1], atol=1e-6)
    scene.reset()
    assert scene.sample_index == 0
    assert scene.center is not None and not scene.center.any()

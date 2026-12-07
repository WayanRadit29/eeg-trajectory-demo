"""Robot arm IK and scene checks."""

import numpy as np

from trajdemo.scene.base import SceneFrame
from trajdemo.scene.ik import two_link_ik
from trajdemo.scene.robot_arm import RobotArmScene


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
    frame = SceneFrame(
        sample_index=5,
        true_xyz=np.array([0.05, 0.02, 0.04], dtype=np.float32),
        pred_xyz=None,
    )
    scene.update(frame)
    assert scene.sample_index == 5
    scene.reset()
    assert scene.sample_index == 0
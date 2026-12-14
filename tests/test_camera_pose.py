"""The wrist camera rotation from visualization.json, as Rerun (xyzw) and MuJoCo (wxyz) get it.

The expected values were taken from the hand-written quaternion code this replaced, so a change in axis order or
quaternion layout shows up here. A quaternion and its negation are the same rotation, so they compare up to sign.
"""

import json

import numpy as np
import pytest

from so101.utils.paths import VIS_DEFAULTS_PATH
from so101.viz.config import wrist_camera_rotation

# Every angle non-zero, so a swapped axis order or intrinsic/extrinsic mix-up changes the result.
CAMERA = {
    "parent_link": "gripper_link",
    "xyz_m": [0.01, 0.04, -0.03],
    "rpy_deg": [170.0, -20.0, 35.0],
    "roll_about_view_axis_deg": 15.0,
    "fov_y_deg": 55.0,
}
RERUN_XYZW = [0.968783819592, 0.155454816898, 0.193053845396, 0.004682262113]
MUJOCO_WXYZ = [-0.968783819592, 0.004682262113, 0.193053845396, -0.155454816898]


def assert_same_rotation(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    sign = 1.0 if np.dot(actual, expected) >= 0 else -1.0
    assert sign * actual == pytest.approx(expected, abs=1e-9)


def test_rerun_quaternion_is_mount_then_view_roll():
    assert_same_rotation(wrist_camera_rotation(CAMERA).as_quat(), RERUN_XYZW)


def test_default_camera_is_flipped_about_x():
    cam = json.loads(VIS_DEFAULTS_PATH.read_text())["wrist_camera"]
    assert_same_rotation(wrist_camera_rotation(cam).as_quat(), [1.0, 0.0, 0.0, 0.0])


@pytest.mark.sim
def test_mujoco_camera_pose():
    pytest.importorskip("mujoco")
    from so101.sim.model import wrist_camera_pose

    pos, quat, fovy = wrist_camera_pose(CAMERA)
    assert pos == CAMERA["xyz_m"]
    assert fovy == CAMERA["fov_y_deg"]
    assert_same_rotation(quat, MUJOCO_WXYZ)


@pytest.mark.sim
def test_mujoco_default_camera_looks_like_the_rerun_one():
    """The default mount (180° about X) and MuJoCo's own 180° turn about X cancel: the identity."""
    pytest.importorskip("mujoco")
    from so101.sim.model import wrist_camera_pose

    cam = json.loads(VIS_DEFAULTS_PATH.read_text())["wrist_camera"]
    assert_same_rotation(wrist_camera_pose(cam)[1], [1.0, 0.0, 0.0, 0.0])

"""so101.kinematics: the arm points from joint angles, without mujoco (tests/test_sim_kinematics.py checks MuJoCo)."""

import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from so101.conventions import JOINTS
from so101.kinematics import DEFAULT_ARM, GRIPPER_FRAME_JOINT, POINTS, ArmPoints, load_arm
from so101.math3d import rpy_to_quat_xyzw
from so101.paths import KINEMATICS_DEFAULTS_PATH

HOME = dict.fromkeys(JOINTS, 0.0)
HOME_TIP = (0.391, 0.000, 0.227)  # metres: the gripper frame with every joint at 0 rad


def test_home_gripper_frame():
    np.testing.assert_allclose(ArmPoints().positions(HOME)["gripper_frame"], HOME_TIP, rtol=0, atol=1e-3)


def test_every_point_is_returned():
    assert set(ArmPoints().positions(HOME)) == set(POINTS)


def test_shoulder_pan_rotates_about_the_base_z_axis():
    arm = ArmPoints()
    home = arm.positions(HOME)
    turned = arm.positions(HOME | {"shoulder_pan": np.pi / 2})
    for name in POINTS:
        # same height and distance from the base axis; the pan axis is 3.9 cm in front of the origin
        assert turned[name][2] == pytest.approx(home[name][2], abs=1e-4)
        axis = np.array([0.0388353, 0.0])
        assert np.linalg.norm(turned[name][:2] - axis) == pytest.approx(np.linalg.norm(home[name][:2] - axis), abs=1e-4)


def test_the_gripper_joint_moves_only_the_moving_jaw():
    arm = ArmPoints()
    closed, opened = arm.positions(HOME), arm.positions(HOME | {"gripper": 1.5})
    for name in POINTS:
        moved = not np.allclose(closed[name], opened[name])
        assert moved == (name == "moving_jaw_tip"), name


def test_observation_keys_work():
    arm = ArmPoints()
    q = dict(zip(JOINTS, np.linspace(-0.5, 0.5, len(JOINTS)), strict=True))
    keyed = {f"{joint}.pos": value for joint, value in q.items()}
    for name, position in arm.positions(q).items():
        np.testing.assert_array_equal(arm.positions(keyed)[name], position)


def test_a_missing_joint_raises():
    q = dict(HOME)
    del q["wrist_flex"]
    with pytest.raises(KeyError, match="wrist_flex"):
        ArmPoints().positions(q)


# --- Where the numbers come from: the packaged URDF (via yourdfpy) and kinematics.json ---


def urdf_origin(origin: ET.Element | None) -> np.ndarray:
    """A URDF <origin> as a 4x4 transform, read without yourdfpy: rotation Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()] if origin is not None else [0.0] * 3
    roll, pitch, yaw = [float(v) for v in origin.get("rpy", "0 0 0").split()] if origin is not None else [0.0] * 3
    x, y, z, w = rpy_to_quat_xyzw(roll, pitch, yaw)
    transform = np.eye(4)
    transform[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    transform[:3, 3] = xyz
    return transform


def test_the_chain_is_the_packaged_urdf():
    urdf = KINEMATICS_DEFAULTS_PATH.parent / json.loads(KINEMATICS_DEFAULTS_PATH.read_text())["urdf"]
    joints = {joint.get("name"): joint for joint in ET.parse(urdf).getroot().findall("joint")}
    assert [joint for joint, *_ in DEFAULT_ARM.chain] == [*JOINTS, None]
    for joint, parent, child, origin in DEFAULT_ARM.chain:
        element = joints[joint or GRIPPER_FRAME_JOINT]
        assert (parent, child) == (element.find("parent").get("link"), element.find("child").get("link"))
        np.testing.assert_allclose(origin, urdf_origin(element.find("origin")), rtol=0, atol=1e-12, err_msg=joint)


def write_arm(tmp_path, edit_urdf=None, edit_points=None):
    """A copy of the packaged kinematics.json + URDF in `tmp_path`, changed by the two callbacks."""
    data = json.loads(KINEMATICS_DEFAULTS_PATH.read_text())
    tree = ET.parse(KINEMATICS_DEFAULTS_PATH.parent / data["urdf"])
    if edit_urdf:
        edit_urdf(tree.getroot())
    if edit_points:
        edit_points(data["points"])
    tree.write(tmp_path / data["urdf"])
    (tmp_path / "kinematics.json").write_text(json.dumps(data))
    return tmp_path / "kinematics.json"


def test_a_copy_of_the_packaged_files_loads_the_same(tmp_path):
    arm = load_arm(write_arm(tmp_path))
    assert arm.points == POINTS
    for (joint, *_, origin), (_, *_, expected) in zip(arm.chain, DEFAULT_ARM.chain, strict=True):
        np.testing.assert_array_equal(origin, expected, err_msg=joint)


def joint_element(root: ET.Element, name: str) -> ET.Element:
    return next(joint for joint in root.findall("joint") if joint.get("name") == name)


@pytest.mark.parametrize(
    ("edit_urdf", "message"),
    [
        (lambda root: root.remove(joint_element(root, "wrist_flex")), "no joint 'wrist_flex'"),
        (lambda root: joint_element(root, "elbow_flex").find("axis").set("xyz", "1 0 0"), "'elbow_flex' turns about"),
        (lambda root: joint_element(root, "gripper").set("type", "prismatic"), "'gripper' is prismatic"),
        (
            lambda root: joint_element(root, "elbow_flex").find("parent").set("link", "wrist_link"),
            "'elbow_flex' hangs from 'wrist_link'",
        ),
    ],
    ids=["missing joint", "axis not z", "not revolute", "not a chain"],
)
def test_a_urdf_that_does_not_fit_raises(tmp_path, edit_urdf, message):
    with pytest.raises(ValueError, match=message):
        load_arm(write_arm(tmp_path, edit_urdf=edit_urdf))


@pytest.mark.parametrize(
    ("edit_points", "message"),
    [
        (lambda points: points["elbow"].update(link="table"), "'elbow' is on 'table'"),
        (lambda points: points["wrist"].update(offset=[0.0, 0.0]), "'wrist': offset"),
        (lambda points: points["wrist"].update(radius=-0.01), "'wrist': radius"),
    ],
    ids=["unknown link", "short offset", "negative radius"],
)
def test_points_that_do_not_fit_raise(tmp_path, edit_points, message):
    with pytest.raises(ValueError, match=message):
        load_arm(write_arm(tmp_path, edit_points=edit_points))


def test_arm_points_take_another_arm(tmp_path):
    arm = load_arm(write_arm(tmp_path, edit_points=lambda points: points["elbow"].update(radius=0.05)))
    assert ArmPoints(arm).points["elbow"].radius == 0.05
    assert POINTS["elbow"].radius == 0.03

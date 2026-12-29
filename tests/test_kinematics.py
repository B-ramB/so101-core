"""so101.kinematics: the arm points from joint angles, without mujoco (tests/test_sim_kinematics.py checks MuJoCo).

The test SO101_HOME has no fetched URDFs, so unless a test writes one, the arm is the packaged fallback.
"""

import json
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from so101.conventions import JOINTS
from so101.description import RobotDescription
from so101.kinematics import GRIPPER_FRAME_JOINT, ArmPoints, active_arm, load_arm, urdf_sha256
from so101.utils.paths import (
    DESCRIPTION_CONFIG_PATH,
    FALLBACK_URDF,
    FOLLOWER_URDF,
    KINEMATICS_DEFAULTS_PATH,
    SO101_HOME,
)

HOME = dict.fromkeys(JOINTS, 0.0)
HOME_TIP = (0.391, 0.000, 0.227)  # metres: the gripper frame with every joint at 0 rad


def test_home_gripper_frame():
    np.testing.assert_allclose(ArmPoints().positions(HOME)["gripper_frame"], HOME_TIP, rtol=0, atol=1e-3)


def test_every_point_is_returned():
    arm = ArmPoints()
    assert set(arm.positions(HOME)) == set(arm.points)


def test_shoulder_pan_rotates_about_the_base_z_axis():
    arm = ArmPoints()
    home = arm.positions(HOME)
    turned = arm.positions(HOME | {"shoulder_pan": np.pi / 2})
    for name in arm.points:
        # same height and distance from the base axis; the pan axis is 3.9 cm in front of the origin
        assert turned[name][2] == pytest.approx(home[name][2], abs=1e-4)
        axis = np.array([0.0388353, 0.0])
        assert np.linalg.norm(turned[name][:2] - axis) == pytest.approx(np.linalg.norm(home[name][:2] - axis), abs=1e-4)


def test_the_gripper_joint_moves_only_the_moving_jaw():
    arm = ArmPoints()
    closed, opened = arm.positions(HOME), arm.positions(HOME | {"gripper": 1.5})
    for name in arm.points:
        moved = not np.allclose(closed[name], opened[name])
        assert moved == (arm.points[name].link == "moving_jaw_so101_v1_link"), name


def random_poses(n, seed=0):
    rng = np.random.default_rng(seed)
    ranges = load_arm().joint_ranges
    return [{joint: rng.uniform(*ranges[joint]) for joint in JOINTS} for _ in range(n)]


def test_the_array_and_the_dict_have_the_same_positions():
    arm = ArmPoints()
    for q in random_poses(5):
        array, _ = arm.jacobian(q)
        np.testing.assert_array_equal(array, arm.position_array(q))
        assert list(arm.positions(q)) == list(arm.names)
        np.testing.assert_array_equal(array, list(arm.positions(q).values()))


def test_the_derivatives_match_a_numeric_check():
    arm, step = ArmPoints(), 1e-6
    for q in random_poses(20):
        _, derivatives = arm.jacobian(q)
        assert derivatives.shape == (len(arm.points), 3, len(JOINTS))
        for j, joint in enumerate(JOINTS):
            up, down = arm.position_array(q | {joint: q[joint] + step}), arm.position_array(q | {joint: q[joint] - step})
            np.testing.assert_allclose(derivatives[:, :, j], (up - down) / (2 * step), rtol=0, atol=1e-8, err_msg=joint)


def test_the_tip_pose_and_its_derivatives():
    arm, step, lever = ArmPoints(), 1e-6, 0.03
    for q in random_poses(5, seed=1):
        positions, derivatives, pose, moves = arm.tip_jacobian(q, lever)
        np.testing.assert_array_equal(positions, arm.position_array(q))
        np.testing.assert_array_equal(derivatives, arm.jacobian(q)[1])
        np.testing.assert_allclose(pose[:3], arm.positions(q)["gripper_frame"], rtol=0, atol=1e-12)
        for j, joint in enumerate(JOINTS):
            up, down = (arm.tip_jacobian(q | {joint: q[joint] + d}, lever)[2] for d in (step, -step))
            np.testing.assert_allclose(moves[:, j], (up - down) / (2 * step), rtol=0, atol=1e-8, err_msg=joint)


def test_fingertips_are_the_points_near_a_jaw_tip():
    arm = ArmPoints()
    tips = {name for name, point in arm.points.items() if point.fingertip}
    assert {"fixed_jaw_tip", "moving_jaw_tip", "gripper_frame"} <= tips
    assert not {"elbow", "wrist"} & tips
    np.testing.assert_array_equal(arm.fingertips, [name in tips for name in arm.names])
    home = arm.positions(HOME)
    fixed = ("gripper_link", "gripper_frame_link")  # one rigid part
    for name, point in arm.points.items():
        tip = "fixed_jaw_tip" if point.link in fixed else "moving_jaw_tip"
        if point.link in (*fixed, "moving_jaw_so101_v1_link"):
            assert (np.linalg.norm(home[name] - home[tip]) <= 0.03) == (name in tips), name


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


# --- Where the numbers come from: the follower URDF (via yourdfpy) and kinematics.json ---


def urdf_origin(origin: ET.Element | None) -> np.ndarray:
    """A URDF <origin> as a 4x4 transform, read without yourdfpy: rotation Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()] if origin is not None else [0.0] * 3
    roll, pitch, yaw = [float(v) for v in origin.get("rpy", "0 0 0").split()] if origin is not None else [0.0] * 3
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("xyz", [roll, pitch, yaw]).as_matrix()
    transform[:3, 3] = xyz
    return transform


def test_the_chain_is_the_urdf():
    joints = {joint.get("name"): joint for joint in ET.parse(FALLBACK_URDF).getroot().findall("joint")}
    arm = load_arm()
    assert [joint for joint, *_ in arm.chain] == [*JOINTS, None]
    for joint, parent, child, origin in arm.chain:
        element = joints[joint or GRIPPER_FRAME_JOINT]
        assert (parent, child) == (element.find("parent").get("link"), element.find("child").get("link"))
        np.testing.assert_allclose(origin, urdf_origin(element.find("origin")), rtol=0, atol=1e-12, err_msg=joint)
    for joint, (lower, upper) in arm.joint_ranges.items():
        limit = joints[joint].find("limit")
        assert (lower, upper) == (float(limit.get("lower")), float(limit.get("upper")))


def test_the_packaged_points_were_checked_against_the_packaged_urdf():
    assert load_arm().checked


def write_arm(folder, edit_urdf=None, edit_points=None):
    """A copy of the packaged kinematics.json + URDF in `folder`, changed by the two callbacks. Returns both paths."""
    folder.mkdir(parents=True, exist_ok=True)
    data = json.loads(KINEMATICS_DEFAULTS_PATH.read_text())
    tree = ET.parse(FALLBACK_URDF)
    if edit_urdf:
        edit_urdf(tree.getroot())
    if edit_points:
        edit_points(data["points"])
    tree.write(folder / "arm.urdf")
    (folder / "kinematics.json").write_text(json.dumps(data))
    return folder / "kinematics.json", folder / "arm.urdf"


def test_a_copy_of_the_packaged_files_loads_the_same(tmp_path):
    arm = load_arm(*write_arm(tmp_path))
    packaged = load_arm()
    assert arm.points == packaged.points
    for (joint, *_, origin), (_, *_, expected) in zip(arm.chain, packaged.chain, strict=True):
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
        (
            lambda root: joint_element(root, "wrist_roll").remove(joint_element(root, "wrist_roll").find("limit")),
            "'wrist_roll' has no <limit",
        ),
    ],
    ids=["missing joint", "axis not z", "not revolute", "not a chain", "no limit"],
)
def test_a_urdf_that_does_not_fit_raises(tmp_path, edit_urdf, message):
    with pytest.raises(ValueError, match=message):
        load_arm(*write_arm(tmp_path, edit_urdf=edit_urdf))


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
        load_arm(*write_arm(tmp_path, edit_points=edit_points))


def test_arm_points_take_another_arm(tmp_path):
    arm = load_arm(*write_arm(tmp_path, edit_points=lambda points: points["elbow"].update(radius=0.05)))
    assert ArmPoints(arm).points["elbow"].radius == 0.05
    assert ArmPoints().points["elbow"].radius == 0.03


# --- Which URDF: the one in use (description.json), the packaged copy only as the stock fallback ---


def stretch_upper_arm(factor):
    """A URDF edit: the elbow sits `factor` times as far from the shoulder (a longer upper arm)."""

    def edit(root):
        origin = joint_element(root, "elbow_flex").find("origin")
        origin.set("xyz", " ".join(str(float(v) * factor) for v in origin.get("xyz").split()))

    return edit


def test_without_fetched_urdfs_the_packaged_copy_is_used_with_a_warning(capsys):
    arm = active_arm()
    assert arm.urdf == FALLBACK_URDF.resolve()
    err = capsys.readouterr().err
    assert "Warning: no follower URDF" in err
    assert "so101-fetch-urdfs" in err
    assert "not checked" not in err  # the packaged points were checked against the packaged URDF


def test_the_warning_is_printed_once(capsys):
    active_arm()
    ArmPoints()
    assert capsys.readouterr().err.count("Warning: no follower URDF") == 1


def test_a_fetched_urdf_is_used_instead_of_the_packaged_copy(capsys):
    FOLLOWER_URDF.parent.mkdir(parents=True)
    shutil.copyfile(FALLBACK_URDF, FOLLOWER_URDF)
    assert active_arm().urdf == FOLLOWER_URDF.resolve()
    assert capsys.readouterr().err == ""  # the same file as the packaged one: checked, no fallback


def test_a_longer_arm_moves_its_points_and_warns_that_they_were_not_checked(capsys):
    _, urdf = write_arm(FOLLOWER_URDF.parent, edit_urdf=stretch_upper_arm(1.5))
    urdf.rename(FOLLOWER_URDF)
    stock = ArmPoints(load_arm()).positions(HOME)
    longer = ArmPoints().positions(HOME)
    # the upper arm points up at home: the elbow and everything after it are higher, the lower arm is as long
    assert longer["elbow"][2] > stock["elbow"][2] + 0.05
    assert longer["wrist"][2] > stock["wrist"][2] + 0.05
    for a, b in (("elbow", "wrist"), ("wrist", "gripper_frame")):
        assert np.linalg.norm(longer[b] - longer[a]) == pytest.approx(np.linalg.norm(stock[b] - stock[a]), abs=1e-9)
    err = capsys.readouterr().err
    assert "were not checked against" in err
    assert "so101-urdf check" in err


def test_a_custom_description_without_its_urdf_raises():
    RobotDescription(SO101_HOME / "robots" / "x" / "x.urdf", None, KINEMATICS_DEFAULTS_PATH).save()
    with pytest.raises(FileNotFoundError, match="x.urdf"):
        active_arm()


def test_a_recorded_fingerprint_silences_the_warning(tmp_path, capsys):
    points, urdf = write_arm(tmp_path, edit_urdf=stretch_upper_arm(1.2))
    data = json.loads(points.read_text())
    data["checked"] = {"urdf_sha256": urdf_sha256(urdf)}
    points.write_text(json.dumps(data))
    RobotDescription(urdf, None, points).save()
    assert DESCRIPTION_CONFIG_PATH.exists()
    assert active_arm().checked
    assert capsys.readouterr().err == ""

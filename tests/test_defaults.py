import json
from importlib.resources import files

from so101.conventions import JOINTS
from so101.kinematics import load_arm


def load_default_visualization() -> dict:
    return json.loads(files("so101").joinpath("defaults/visualization.json").read_text())


def test_visualization_defaults_is_valid_json():
    assert isinstance(load_default_visualization(), dict)


def test_visualization_defaults_cover_every_joint():
    joints = load_default_visualization()["joints"]
    assert set(joints) == set(JOINTS)
    for name in JOINTS:
        assert isinstance(joints[name]["offset"], (int, float))
        assert isinstance(joints[name]["invert"], bool)


def load_default_safety() -> dict:
    return json.loads(files("so101").joinpath("defaults/safety.json").read_text())


def test_safety_defaults_cover_every_joint():
    safety = load_default_safety()
    assert set(safety["joint_limits"]) == set(JOINTS)
    assert set(safety["max_step"]) == set(JOINTS)


def test_safety_defaults_lie_inside_the_model_range():
    """Strictly inside the stock follower URDF's joint ranges (the MuJoCo ctrlrange), with room to spare."""
    ranges = load_arm().joint_ranges
    for joint, (lower, upper) in load_default_safety()["joint_limits"].items():
        urdf_lower, urdf_upper = ranges[joint]
        assert urdf_lower < lower < upper < urdf_upper, joint


def test_safety_default_wrist_roll_is_well_under_a_full_turn():
    lower, upper = load_default_safety()["joint_limits"]["wrist_roll"]
    assert upper - lower < 2 * 3.14159 * 0.9

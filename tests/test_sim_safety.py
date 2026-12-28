"""SafeFollower around MujocoFollower: unsafe inputs never move the sim arm past the soft limits.

Needs the `sim` extra and the URDFs, like test_sim_follower.py; the model is generated into a temp dir.

The arm runs in `so101.xml` (no floor, no box): SafeFollower limits joint targets, not collisions, and in scene_box.xml
the box stops the arm long before the soft limits. The joint-limit tests turn the workspace off (the default z_min holds
the elbow long before its soft limit); the workspace tests use the defaults.
"""

from dataclasses import replace

import numpy as np
import pytest

from so101.conventions import JOINTS
from so101.kinematics import ArmPoints
from so101.safety import SafeFollower, SafetyLimits, UnsafeActionError, Workspace
from so101.utils.paths import CONFIG_DIR_NAME, find_project_root

pytest.importorskip("mujoco")
from so101.sim.follower import MujocoFollower
from so101.sim.model import ensure_model

pytestmark = pytest.mark.sim

URDF = find_project_root() / CONFIG_DIR_NAME / "urdf" / "so101_new_calib.urdf"
CONTROL_HZ = 30
LIMITS = replace(SafetyLimits.defaults(), workspace=Workspace())  # joint limits only
DEFAULTS = SafetyLimits.defaults()  # with the default workspace (z_min = 0.01 m)
SCENE = "so101.xml"
# rad: the soft limits bound the targets; the servos overshoot a full max_step move by up to ~0.085 rad (measured
# over 5 seeds). 0.1 is the margin between the default soft limits and the model's joint range.
QPOS_TOLERANCE = 0.1


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    if not URDF.exists():
        pytest.skip(f"no URDF at {URDF}; run `uv run so101-fetch-urdfs`")
    return ensure_model(URDF, tmp_path_factory.mktemp("mujoco"))


def make_robot(model_dir, limits):
    return SafeFollower(MujocoFollower(control_hz=CONTROL_HZ, scene=SCENE, urdf=URDF, dest=model_dir), limits)


@pytest.fixture
def robot(model_dir):
    robot = make_robot(model_dir, LIMITS)
    robot.connect()
    yield robot
    robot.disconnect(rest=False)  # the rest move is tested on its own


def test_far_target_moves_gradually_and_stops_at_the_soft_limit(robot):
    upper = LIMITS.joint_limits["elbow_flex"][1]
    step = LIMITS.max_step["elbow_flex"]
    previous = robot.get_observation()["elbow_flex.pos"]
    for _ in range(2 * CONTROL_HZ):
        sent = robot.send_action({"elbow_flex.pos": 3.0})["elbow_flex.pos"]
        assert sent - previous <= step + 1e-9
        assert sent <= upper
        previous = sent
    assert sent == pytest.approx(upper)
    assert robot.last_clipped == {"elbow_flex.pos": (3.0, pytest.approx(upper))}
    sim = robot.robot
    assert sim.data.ctrl[sim.model.actuator("elbow_flex").id] == pytest.approx(upper)
    # The arm moved most of the way; self-collision (gripper against shoulder) stops it just short of the limit.
    assert 1.3 < robot.get_observation()["elbow_flex.pos"] <= upper + QPOS_TOLERANCE


def test_nan_raises_without_moving_anything(robot):
    sim = robot.robot
    ctrl, qpos = sim.data.ctrl.copy(), sim.data.qpos.copy()
    with pytest.raises(UnsafeActionError):
        robot.send_action({"shoulder_pan.pos": 0.5, "elbow_flex.pos": float("nan")})
    np.testing.assert_array_equal(sim.data.ctrl, ctrl)
    np.testing.assert_array_equal(sim.data.qpos, qpos)


def test_random_actions_stay_inside_the_soft_limits(robot):
    rng = np.random.default_rng(0)
    extremes = [-10.0, 10.0, -1e6, 1e6]
    for _ in range(500):
        joints = rng.choice(JOINTS, size=rng.integers(1, len(JOINTS) + 1), replace=False)
        action = {
            f"{joint}.pos": float(rng.choice(extremes) if rng.random() < 0.3 else rng.uniform(-4, 4))
            for joint in joints
        }
        sent = robot.send_action(action)
        for key, value in sent.items():
            lower, upper = LIMITS.joint_limits[key.removesuffix(".pos")]
            assert lower <= value <= upper, (key, value)
        obs = robot.get_observation()
        for joint in JOINTS:
            lower, upper = LIMITS.joint_limits[joint]
            assert lower - QPOS_TOLERANCE <= obs[f"{joint}.pos"] <= upper + QPOS_TOLERANCE, joint


def test_the_table_stops_the_gripper_just_above_it(model_dir):
    """Bending the elbow from home swings the gripper down into the table (z = 0); the workspace holds it above."""
    arm, z_min = ArmPoints(), DEFAULTS.workspace.z_min
    robot = make_robot(model_dir, DEFAULTS)
    robot.connect()
    try:
        for _ in range(2 * CONTROL_HZ):
            robot.send_action({"elbow_flex.pos": 3.0})
        assert robot.last_held
        goal = dict(robot._goal)
        lowest = min(p[2] - arm.points[name].radius for name, p in arm.positions(goal).items())
        assert z_min <= lowest < z_min + 0.05  # stopped within one step of the table
        sim = robot.robot
        tip = sim.data.body("gripper_frame_link").xpos
        assert tip[2] > 0.0  # the simulated gripper really is above the table, not just the targets

        sent = robot.send_action({"elbow_flex.pos": 0.0})  # moving away from the table is never held
        assert not robot.last_held
        assert sent["elbow_flex.pos"] < goal["elbow_flex"]
    finally:
        robot.disconnect(rest=False)


def test_the_sim_arm_follows_along_the_table_and_the_gripper_works(model_dir):
    """The leader drags 12 cm sideways with its tip below the table; the arm follows above it and still grips."""
    arm = ArmPoints()
    above = dict(zip(JOINTS, (0.0, 0.24, -0.13, 1.46, 0.0, 0.3), strict=True))
    pressed = above | {"shoulder_lift": 0.47, "elbow_flex": 0.15, "wrist_flex": 0.95}
    pan = 0.55  # about 12 cm at this reach
    path = [above] * 20 + [pressed] * 10 + [pressed | {"shoulder_pan": pan * i / 30} for i in range(31)]
    path += [pressed | {"shoulder_pan": pan, "gripper": 0.0}] * CONTROL_HZ
    robot = make_robot(model_dir, DEFAULTS)
    robot.connect()
    try:
        for q in path:
            robot.send_action({f"{joint}.pos": value for joint, value in q.items()})
            assert DEFAULTS.workspace.arm_excess(arm.positions(robot._goal), arm.points) <= 1e-9
        assert robot.last_held
        obs = robot.get_observation()
        leader, follower = arm.positions(path[-1])["gripper_frame"], arm.positions(obs)["gripper_frame"]
        assert leader[2] < 0.0 < follower[2]
        assert np.linalg.norm(leader[:2] - follower[:2]) < 0.015
        assert obs["gripper.pos"] == pytest.approx(0.0, abs=0.05)
    finally:
        robot.disconnect(rest=False)


FAR_POSES = [
    {
        "shoulder_pan": 1.5,
        "shoulder_lift": 0.8,
        "elbow_flex": -1.0,
        "wrist_flex": -1.2,
        "wrist_roll": 2.5,
        "gripper": 1.5,
    },
    {
        "shoulder_pan": -1.7,
        "shoulder_lift": 0.0,
        "elbow_flex": 0.0,
        "wrist_flex": 1.4,
        "wrist_roll": -2.5,
        "gripper": 0.0,
    },
]


@pytest.mark.parametrize("far", FAR_POSES)
def test_rest_moves_the_arm_from_a_far_pose_to_the_rest_pose(model_dir, far):
    """With the default limits (workspace too): the arm ends within the tolerance of rest_pose, and disconnects."""
    robot = make_robot(model_dir, DEFAULTS)
    robot.connect()
    for _ in range(3 * CONTROL_HZ):
        robot.send_action({f"{joint}.pos": value for joint, value in far.items()})
    obs = robot.get_observation()
    assert all(abs(obs[f"{joint}.pos"] - value) < 0.1 for joint, value in far.items())  # really far away

    sim = robot.robot
    assert robot.rest(hz=1000.0)  # sim time advances per command; no need to wait in real time
    obs = robot.get_observation()
    for joint, value in DEFAULTS.rest_pose.items():
        assert obs[f"{joint}.pos"] == pytest.approx(value, abs=0.05), joint
    assert not robot.last_held

    robot.disconnect(rest=False)
    assert not sim.is_connected

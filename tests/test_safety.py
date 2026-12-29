"""SafeFollower, SafetyLimits and Workspace with a fake follower that records what it receives (no hardware, no mujoco)."""

import itertools
import json
import logging
import math
import random
import time
from dataclasses import replace

import numpy as np
import pytest

from so101.conventions import JOINTS
from so101.kinematics import ArmPoints, load_arm
from so101.robot import Follower
from so101.safety import (
    SafeFollower,
    SafetyLimits,
    UnsafeActionError,
    Workspace,
    WorkspaceLimit,
    WorkspaceSlider,
    leaves_workspace,
    save_rest_pose,
)

STEP = 0.17
LIMIT = 2.0
LIMITS = SafetyLimits(
    joint_limits={joint: (-LIMIT, LIMIT) for joint in JOINTS},
    max_step={joint: STEP for joint in JOINTS},
)


class FakeFollower:
    """Records every action, returns it as sent, and reports the last goals as the observation."""

    def __init__(self, start=None):
        self.is_connected = False
        self.sent: list[dict] = []
        self.position = {joint: 0.0 for joint in JOINTS} | (start or {})
        self.observation_features = self.action_features = {f"{joint}.pos": float for joint in JOINTS}

    def connect(self):
        self.is_connected = True

    def disconnect(self):
        self.is_connected = False

    def get_observation(self):
        return {f"{joint}.pos": value for joint, value in self.position.items()}

    def send_action(self, action):
        self.sent.append(dict(action))
        for key, value in action.items():
            self.position[key.removesuffix(".pos")] = value
        return dict(action)


@pytest.fixture
def fake():
    return FakeFollower()


@pytest.fixture
def safe(fake):
    robot = SafeFollower(fake, LIMITS)
    robot.connect()
    return robot


@pytest.mark.parametrize(
    "action",
    [
        {"elbow_flex.pos": float("nan")},
        {"elbow_flex.pos": float("inf")},
        {"elbow_flex.pos": float("-inf")},
        {"elbow_flex.pos": "1.0"},
        {"elbow_flex.pos": True},
        {"elbow_flex.pos": None},
        {"elbow.pos": 0.1},
        {"elbow_flex": 0.1},
        {"wrist": 0.1},
        {"shoulder_pan.pos": 0.1, "elbow_flex.pos": float("nan")},  # a bad entry next to a good one
        {"shoulder_pan.pos": 0.1, "unknown.pos": 0.1},
    ],
)
def test_bad_action_raises_and_sends_nothing(safe, fake, action):
    with pytest.raises(UnsafeActionError):
        safe.send_action(action)
    assert fake.sent == []


def test_unsafe_action_error_is_a_value_error():
    assert issubclass(UnsafeActionError, ValueError)


def test_send_before_connect_raises(fake):
    with pytest.raises(RuntimeError, match="connect"):
        SafeFollower(fake, LIMITS).send_action({"elbow_flex.pos": 0.1})
    assert fake.sent == []


def test_value_outside_the_limits_is_clamped_and_reported(safe, fake):
    safe.send_action({"elbow_flex.pos": 3.0})
    assert safe.last_clipped == {"elbow_flex.pos": (3.0, pytest.approx(STEP))}
    for _ in range(20):
        sent = safe.send_action({"elbow_flex.pos": 3.0})
    assert sent == {"elbow_flex.pos": LIMIT}
    assert safe.last_clipped == {"elbow_flex.pos": (3.0, LIMIT)}
    assert max(action["elbow_flex.pos"] for action in fake.sent) == LIMIT


def test_a_far_target_is_reached_in_max_steps(safe, fake):
    target = math.radians(90)
    sent = safe.send_action({"wrist_flex.pos": target})
    assert sent["wrist_flex.pos"] == pytest.approx(STEP)
    expected = math.ceil(target / STEP)
    for _ in range(expected - 1):
        sent = safe.send_action({"wrist_flex.pos": target})
    assert sent["wrist_flex.pos"] == pytest.approx(target)
    assert safe.last_clipped == {}
    assert len(fake.sent) == expected
    values = [0.0] + [action["wrist_flex.pos"] for action in fake.sent]
    assert all(abs(b - a) <= STEP + 1e-12 for a, b in itertools.pairwise(values))


def test_step_limit_works_downwards(safe):
    sent = safe.send_action({"shoulder_lift.pos": -1.0})
    assert sent["shoulder_lift.pos"] == pytest.approx(-STEP)


def test_partial_action_changes_only_the_given_joints(safe, fake):
    safe.send_action({"wrist_flex.pos": 0.1})
    assert list(fake.sent[-1]) == ["wrist_flex.pos"]
    safe.send_action({"gripper.pos": 0.1})
    assert list(fake.sent[-1]) == ["gripper.pos"]
    # wrist_flex's goal was kept: the next step starts from 0.1, not from 0
    sent = safe.send_action({"wrist_flex.pos": 1.0})
    assert sent["wrist_flex.pos"] == pytest.approx(0.1 + STEP)


def test_first_goal_is_the_position_at_connect():
    fake = FakeFollower(start={"elbow_flex": 1.0})
    with SafeFollower(fake, LIMITS) as safe:
        sent = safe.send_action({"elbow_flex.pos": 0.0})
    assert sent["elbow_flex.pos"] == pytest.approx(1.0 - STEP)
    assert not fake.is_connected


def test_start_outside_the_limits_moves_back_gradually():
    fake = FakeFollower(start={"elbow_flex": 2.5})
    safe = SafeFollower(fake, LIMITS)
    safe.connect()
    sent = safe.send_action({"elbow_flex.pos": 2.5})
    assert sent["elbow_flex.pos"] == pytest.approx(2.5 - STEP)


def test_empty_action_is_forwarded(safe, fake):
    assert safe.send_action({}) == {}
    assert fake.sent == [{}]


def test_is_a_follower(fake):
    assert isinstance(SafeFollower(fake, LIMITS), Follower)


def test_delegates_features_and_observation(safe, fake):
    assert safe.action_features == fake.action_features
    assert safe.get_observation() == fake.get_observation()
    assert safe.is_connected


# --- SafetyLimits and the limits file ---


def test_defaults_are_valid():
    limits = SafetyLimits.defaults()
    assert set(limits.joint_limits) == set(JOINTS)


def test_load_creates_the_file_from_the_defaults(tmp_path):
    path = tmp_path / "safety.json"
    limits = SafetyLimits.load(path)
    assert path.exists()
    assert limits == SafetyLimits.defaults()


def test_load_fills_missing_keys_from_the_defaults(tmp_path):
    path = tmp_path / "safety.json"
    path.write_text(json.dumps({"joint_limits": {"elbow_flex": [-1.0, 1.58]}}))  # still around the rest pose
    limits = SafetyLimits.load(path)
    defaults = SafetyLimits.defaults()
    assert limits.joint_limits["elbow_flex"] == (-1.0, 1.58)
    assert limits.rest_pose == defaults.rest_pose
    assert limits.joint_limits["wrist_flex"] == defaults.joint_limits["wrist_flex"]
    assert limits.max_step == defaults.max_step


@pytest.mark.parametrize(
    "user",
    [
        {"joint_limits": {"elbow_flex": [1.0, -1.0]}},  # min > max
        {"joint_limits": {"elbow_flex": [1.0, 1.0]}},  # empty range
        {"joint_limits": {"elbow_flex": [-1.0]}},
        {"joint_limits": {"elbow_flex": ["a", 1.0]}},
        {"joint_limits": {"elbow": [-1.0, 1.0]}},  # unknown joint
        {"max_step": {"gripper": 0}},
        {"max_step": {"gripper": -0.1}},
    ],
)
def test_load_rejects_invalid_limits(tmp_path, user):
    path = tmp_path / "safety.json"
    path.write_text(json.dumps(user))
    with pytest.raises(ValueError, match="safety.json"):
        SafetyLimits.load(path)


def test_load_rejects_limits_outside_the_urdf_range(tmp_path):
    path = tmp_path / "safety.json"
    path.write_text(json.dumps({"joint_limits": {"elbow_flex": [-1.0, 1.8]}}))  # the URDF stops at 1.69
    with pytest.raises(ValueError, match=r"safety\.json.*elbow_flex \[-1\.0, 1\.8\] reaches outside the range"):
        SafetyLimits.load(path)


def test_load_checks_the_ranges_of_the_given_arm(tmp_path):
    arm = load_arm()
    narrow = replace(arm, joint_ranges=arm.joint_ranges | {"gripper": (0.0, 0.5)})
    path = tmp_path / "safety.json"
    SafetyLimits.load(path, arm=arm)
    with pytest.raises(ValueError, match="joint_limits.gripper"):
        SafetyLimits.load(path, arm=narrow)


def test_limits_reject_a_missing_joint():
    with pytest.raises(ValueError, match="missing"):
        SafetyLimits({"elbow_flex": (-1.0, 1.0)}, {joint: STEP for joint in JOINTS})


def test_limits_reject_non_finite_values():
    with pytest.raises(ValueError, match="finite"):
        SafetyLimits(dict(LIMITS.joint_limits) | {"gripper": (0.0, math.inf)}, LIMITS.max_step)


# --- Workspace: the Cartesian limits (no mujoco: the FK is so101.kinematics) ---

TABLE = Workspace(z_min=0.01)
WITH_TABLE = replace(LIMITS, workspace=TABLE)
HOLDING = replace(WITH_TABLE, workspace_limit=WorkspaceLimit("hold"))
HOME = dict.fromkeys(JOINTS, 0.0)


def lowest_point(q) -> float:
    arm = ArmPoints()
    return min(p[2] - arm.points[name].radius for name, p in arm.positions(q).items())


def test_arm_excess_uses_the_radii_of_the_given_points():
    arm = ArmPoints()
    positions = arm.positions(HOME)
    fat = {name: replace(point, radius=1.0) for name, point in arm.points.items()}
    floor = Workspace(z_min=0.0)
    assert floor.arm_excess(positions) == floor.arm_excess(positions, arm.points) == 0.0
    assert floor.arm_excess(positions, fat) > 0.0


def test_leaves_workspace_uses_the_radii_of_the_given_arm():
    stock = ArmPoints()
    fat = ArmPoints(replace(stock.arm, points={n: replace(p, radius=1.0) for n, p in stock.points.items()}))
    lower = HOME | {"elbow_flex": 0.3}  # the gripper goes down a little, still far above the table
    assert not leaves_workspace(HOME, lower, Workspace(z_min=0.0), stock)
    assert leaves_workspace(HOME, lower, Workspace(z_min=0.0), fat)


def test_workspace_excess_and_contains():
    box = Workspace(x_min=0.0, x_max=1.0, z_min=0.1)
    assert box.contains((0.5, 5.0, 0.2))  # y is unbounded
    assert box.excess((0.5, 0.0, 0.05)) == pytest.approx(0.05)
    assert box.excess((-0.1, 0.0, 0.0)) == pytest.approx(0.1 + 0.1)  # summed over the bounds
    assert box.excess((0.5, 0.0, 0.12), radius=0.03) == pytest.approx(0.01)  # a sphere must fit
    ring = Workspace(r_min=0.1, r_max=0.4)
    assert ring.contains((0.0, -0.2, -5.0))
    assert ring.excess((0.03, 0.04, 0.0)) == pytest.approx(0.05)  # r = 0.05
    assert ring.excess((0.3, 0.4, 0.0)) == pytest.approx(0.1)  # r = 0.5


def test_arm_excess_is_the_sum_over_the_points():
    rng = random.Random(0)
    arm = ArmPoints()
    workspace = Workspace(x_min=0.0, x_max=0.2, y_min=-0.1, y_max=0.1, z_min=0.05, z_max=0.2, r_min=0.1, r_max=0.25)
    for _ in range(50):
        positions = arm.positions({joint: rng.uniform(-1.5, 1.5) for joint in JOINTS})
        expected = sum(workspace.excess(p, arm.points[name].radius) for name, p in positions.items())
        assert workspace.arm_excess(positions, arm.points) == pytest.approx(expected, abs=1e-12)


def test_an_empty_workspace_is_unbounded():
    assert not Workspace().bounded
    assert Workspace().excess((1e3, -1e3, -1e3)) == 0.0
    assert TABLE.bounded


@pytest.mark.parametrize(
    "bounds",
    [
        {"z_min": 0.2, "z_max": 0.1},
        {"x_min": 0.1, "x_max": 0.1},
        {"r_min": -0.1},
        {"z_min": math.nan},
        {"z_min": "0.1"},
        {"z_min": True},
    ],
)
def test_workspace_rejects_invalid_bounds(bounds):
    with pytest.raises(ValueError, match="workspace"):
        Workspace(**bounds)


def test_workspace_from_dict_rejects_unknown_keys():
    assert Workspace.from_dict({"z_min": 0.02, "x_max": None}) == Workspace(z_min=0.02)
    with pytest.raises(ValueError, match="unknown"):
        Workspace.from_dict({"z_minimum": 0.02})


def test_tightened_takes_the_stricter_bound_of_each():
    base = Workspace(z_min=0.01, x_max=0.5)
    task = Workspace(z_min=0.05, x_min=0.05, x_max=0.8, r_max=0.45)
    assert base.tightened(task) == Workspace(z_min=0.05, x_min=0.05, x_max=0.5, r_max=0.45)
    assert base.tightened(Workspace(z_min=-1.0)) == base  # a task cannot widen it
    assert base.tightened(None) == base


def test_tightened_is_the_intersection():
    rng = random.Random(0)

    def random_workspace():
        bounds = {}
        for axis in "xyz":
            lower, upper = sorted(rng.uniform(-1, 1) for _ in range(2))
            bounds[f"{axis}_min"] = lower if rng.random() < 0.6 else None
            bounds[f"{axis}_max"] = upper if rng.random() < 0.6 else None
        return Workspace(**bounds)

    for _ in range(200):
        a, b = random_workspace(), random_workspace()
        try:
            both = a.tightened(b)
        except ValueError:
            continue  # they do not overlap
        for _ in range(20):
            p = [rng.uniform(-1.2, 1.2) for _ in range(3)]
            assert both.contains(p) == (a.contains(p) and b.contains(p))


def test_tightened_rejects_disjoint_workspaces():
    with pytest.raises(ValueError, match="z_min"):
        Workspace(z_max=0.1).tightened(Workspace(z_min=0.2))


def test_limits_default_to_an_unbounded_workspace():
    assert LIMITS.workspace == Workspace()


def test_limits_with_workspace_only_narrows():
    limits = WITH_TABLE.with_workspace(Workspace(z_min=0.05))
    assert limits.workspace == Workspace(z_min=0.05)
    assert WITH_TABLE.with_workspace(Workspace(z_min=-0.5)).workspace == TABLE
    assert limits.joint_limits == WITH_TABLE.joint_limits


def test_default_workspace_keeps_the_arm_off_the_table():
    assert SafetyLimits.defaults().workspace.z_min == pytest.approx(0.01)


def test_load_reads_the_workspace(tmp_path):
    path = tmp_path / "safety.json"
    path.write_text(json.dumps({"workspace": {"z_min": 0.03, "r_max": 0.4}}))
    workspace = SafetyLimits.load(path).workspace
    assert workspace == Workspace(z_min=0.03, r_max=0.4)


def test_load_adds_the_workspace_to_an_older_file(tmp_path):
    path = tmp_path / "safety.json"
    path.write_text(json.dumps({"joint_limits": {"elbow_flex": [-1.0, 1.58]}}))  # written before the workspace existed
    assert SafetyLimits.load(path).workspace == SafetyLimits.defaults().workspace


@pytest.mark.parametrize("workspace", [{"z_min": 0.2, "z_max": 0.1}, {"zmin": 0.1}, {"z_min": "low"}])
def test_load_rejects_an_invalid_workspace(tmp_path, workspace):
    path = tmp_path / "safety.json"
    path.write_text(json.dumps({"workspace": workspace}))
    with pytest.raises(ValueError, match="safety.json"):
        SafetyLimits.load(path)


def test_leaves_workspace():
    bent = HOME | {"elbow_flex": 1.2}  # the gripper is under the table
    assert lowest_point(bent) < 0.0
    assert not leaves_workspace(HOME, HOME | {"elbow_flex": 0.17}, TABLE)
    assert leaves_workspace(HOME, bent, TABLE)
    assert not leaves_workspace(bent, HOME, TABLE)  # back in
    assert not leaves_workspace(bent, bent | {"shoulder_pan": 0.3}, TABLE)  # no worse
    assert leaves_workspace(bent, bent | {"elbow_flex": 1.3}, TABLE)  # worse
    assert leaves_workspace(bent, bent | {"elbow_flex": 1.201}, TABLE)  # even a little
    assert not leaves_workspace(HOME, bent, Workspace())  # nothing to leave
    keyed = {f"{joint}.pos": value for joint, value in bent.items()}
    assert leaves_workspace(HOME, keyed, TABLE)  # observation / action keys work too


def test_pushing_the_gripper_through_the_table_is_held(fake):
    with SafeFollower(fake, HOLDING) as safe:
        for _ in range(20):
            safe.send_action({"elbow_flex.pos": 3.0})
        assert safe.last_held
        assert "elbow_flex.pos" in safe.last_clipped
        held = fake.position["elbow_flex"]
    assert 0.3 < held < 1.0
    assert lowest_point(fake.position) >= TABLE.z_min
    # one more step would cross the table
    assert lowest_point(fake.position | {"elbow_flex": held + STEP}) < TABLE.z_min


def test_a_held_action_keeps_every_joint_in_it(fake):
    with SafeFollower(fake, HOLDING) as safe:
        for _ in range(20):
            safe.send_action({"elbow_flex.pos": 3.0})
        before = dict(fake.position)
        sent = safe.send_action({"elbow_flex.pos": 3.0, "shoulder_pan.pos": 0.5})
    assert sent == {"elbow_flex.pos": before["elbow_flex"], "shoulder_pan.pos": before["shoulder_pan"]}


def test_moving_away_from_the_table_passes(fake):
    with SafeFollower(fake, WITH_TABLE) as safe:
        for _ in range(20):
            safe.send_action({"elbow_flex.pos": 3.0})
        held = fake.position["elbow_flex"]
        sent = safe.send_action({"elbow_flex.pos": 0.0})
        assert not safe.last_held
    assert sent["elbow_flex.pos"] == pytest.approx(held - STEP)


def test_moving_along_the_table_at_a_safe_height_works(fake):
    with SafeFollower(fake, WITH_TABLE) as safe:
        for _ in range(20):
            safe.send_action({"elbow_flex.pos": 3.0})  # gripper just above the table
        for _ in range(5):
            sent = safe.send_action({"shoulder_pan.pos": 1.0})  # panning keeps the height
            assert not safe.last_held
    assert sent["shoulder_pan.pos"] == pytest.approx(5 * STEP)


def test_starting_under_the_table_allows_moves_that_do_not_make_it_worse():
    fake = FakeFollower(start={"elbow_flex": 1.2})
    with SafeFollower(fake, WITH_TABLE) as safe:
        safe.send_action({"elbow_flex.pos": 2.0})  # deeper: held
        assert safe.last_held
        assert fake.position["elbow_flex"] == pytest.approx(1.2)
        safe.send_action({"shoulder_pan.pos": 0.2})  # sideways, no deeper: passes
        assert not safe.last_held
        safe.send_action({"elbow_flex.pos": 0.0})  # back up: passes
        assert not safe.last_held
    assert fake.position["elbow_flex"] == pytest.approx(1.2 - STEP)


def test_a_task_workspace_narrows_the_one_from_the_limits(fake):
    task = Workspace(z_min=0.1)
    with SafeFollower(fake, WITH_TABLE, workspace=task) as safe:
        assert safe.limits.workspace == task
        for _ in range(20):
            safe.send_action({"elbow_flex.pos": 3.0})
    assert lowest_point(fake.position) >= 0.1
    loose = SafeFollower(FakeFollower(), WITH_TABLE, workspace=Workspace(z_min=-1.0))
    assert loose.limits.workspace == TABLE


# --- Sliding along the edge of the workspace ---

DEFAULTS = SafetyLimits.defaults()
WORKSPACES = {
    "table": Workspace(z_min=0.01),
    "box": Workspace(x_min=-0.2, x_max=0.33, y_min=-0.2, y_max=0.2, z_min=0.01, z_max=0.4),
    "reach": Workspace(z_min=0.01, r_max=0.3),
    "task": DEFAULTS.workspace.tightened(Workspace(z_min=0.05, r_max=0.4)),
}
# The gripper points down with its tip at x = 0.25 m, 5 cm above the table; 3 cm below it; and 5 cm further out
ABOVE = dict(zip(JOINTS, (0.0, 0.24, -0.13, 1.46, 0.0, 0.3), strict=True))
PRESSED = ABOVE | {"shoulder_lift": 0.47, "elbow_flex": 0.15, "wrist_flex": 0.95}
AHEAD = ABOVE | {"shoulder_lift": 0.53, "elbow_flex": -0.56, "wrist_flex": 1.55}


def keyed(q):
    return {f"{joint}.pos": value for joint, value in q.items()}


def excess(workspace, q):
    arm = ArmPoints()
    return workspace.arm_excess(arm.positions(q), arm.points)


def tip(q):
    return ArmPoints().positions(q)["gripper_frame"]


def random_pose(rng, limits=DEFAULTS):
    return {joint: rng.uniform(*limits.joint_limits[joint]) for joint in JOINTS}


def random_pose_inside(rng, workspace):
    while excess(workspace, q := random_pose(rng)) > 0:
        pass
    return q


def sliding(start, workspace=TABLE, mode="slide", touch_depth=0.0, **options):
    limits = replace(DEFAULTS, workspace=workspace, workspace_limit=WorkspaceLimit(mode, touch_depth=touch_depth))
    fake = FakeFollower(start=start)
    robot = SafeFollower(fake, limits, **options)
    robot.connect()
    return robot, fake


@pytest.mark.parametrize("name", WORKSPACES)
def test_random_commands_never_leave_the_workspace(name):
    rng, workspace = random.Random(0), WORKSPACES[name]
    for _ in range(12):
        robot, fake = sliding(random_pose_inside(rng, workspace), workspace)
        for _ in range(3):
            request = random_pose(rng)
            for _ in range(15):
                before = dict(fake.position)
                robot.send_action(keyed(request))
                assert excess(workspace, fake.position) <= 1e-9
                for joint in JOINTS:
                    assert abs(fake.position[joint] - before[joint]) <= DEFAULTS.max_step[joint] + 1e-9, joint
                    lower, upper = DEFAULTS.joint_limits[joint]
                    assert lower <= fake.position[joint] <= upper, joint


def test_commands_that_the_hold_rule_allows_pass_unchanged():
    rng, passed = random.Random(1), 0
    for _ in range(150):
        start, request = random_pose_inside(rng, TABLE), random_pose(rng)
        slide, _ = sliding(start)
        hold, _ = sliding(start, mode="hold")
        sent = hold.send_action(keyed(request))
        if not hold.last_held:
            passed += 1
            assert slide.send_action(keyed(request)) == sent
            assert not slide.last_held
    assert passed > 50


def test_the_arm_follows_the_leader_along_the_table():
    robot, fake = sliding(ABOVE)
    for _ in range(20):
        robot.send_action(keyed(PRESSED))
    assert tip(PRESSED)[2] < 0.0
    assert robot.last_held
    for i in range(30):
        robot.send_action(keyed(PRESSED | {"shoulder_pan": 0.02 * i}))
    for _ in range(10):
        robot.send_action(keyed(PRESSED | {"shoulder_pan": 0.6}))
    np.testing.assert_allclose(tip(fake.position)[:2], tip(PRESSED | {"shoulder_pan": 0.6})[:2], rtol=0, atol=0.01)
    assert TABLE.z_min <= lowest_point(fake.position) < TABLE.z_min + 0.002


def test_pushing_against_a_wall_does_not_sink_the_arm():
    wall = Workspace(z_min=0.01, x_max=0.31)  # the gripper body reaches further than its tip
    robot, fake = sliding(ABOVE, wall)
    assert excess(wall, AHEAD) > 0
    for _ in range(30):
        robot.send_action(keyed(AHEAD))
    assert robot.last_held
    assert tip(fake.position)[2] == pytest.approx(tip(AHEAD)[2], abs=0.01)


def test_the_gripper_works_while_the_leader_presses_into_the_table():
    robot, fake = sliding(ABOVE)
    for target in (0.3, 1.2, 0.0):
        for _ in range(20):
            robot.send_action(keyed(PRESSED | {"gripper": target}))
        assert robot.last_held
        assert fake.position["gripper"] == pytest.approx(target, abs=1e-6)
        assert excess(TABLE, fake.position) <= 1e-9


def test_opening_the_gripper_never_moves_the_arm():
    rng, stopped = random.Random(2), 0
    for _ in range(1000):
        start = random_pose_inside(rng, TABLE) | {"gripper": 0.0}
        if excess(TABLE, start) > 0 or excess(TABLE, start | {"gripper": 1.6}) == 0:
            continue
        stopped += 1
        robot, fake = sliding(start)
        for _ in range(8):
            robot.send_action(keyed(start | {"gripper": 1.6}))
        assert fake.position == pytest.approx(start | {"gripper": fake.position["gripper"]}, abs=1e-3)
        assert excess(TABLE, fake.position) <= 1e-9
        assert excess(TABLE, fake.position | {"gripper": fake.position["gripper"] + 0.01}) > 0
    assert stopped > 3


def test_a_partial_action_slides_with_its_own_joints_only(fake):
    with SafeFollower(fake, WITH_TABLE) as safe:
        for _ in range(20):
            sent = safe.send_action({"elbow_flex.pos": 3.0})
        assert list(sent) == ["elbow_flex.pos"]
        assert safe.last_held
        assert lowest_point(fake.position) == pytest.approx(TABLE.z_min, abs=1e-4)
        before = dict(fake.position)
        safe.send_action({"elbow_flex.pos": before["elbow_flex"] + 0.1, "shoulder_pan.pos": 0.5})
    assert fake.position["shoulder_pan"] > before["shoulder_pan"] + 0.1


def test_the_arm_comes_to_rest_at_the_edge():
    """No swinging back and forth, also when the request can't be reached."""
    rng = random.Random(3)
    for name in ("table", "reach"):
        for _ in range(8):
            robot, fake = sliding(random_pose_inside(rng, WORKSPACES[name]), WORKSPACES[name])
            request = keyed(random_pose(rng))
            for _ in range(80):
                robot.send_action(request)
            before = dict(fake.position)
            robot.send_action(request)
            assert fake.position == pytest.approx(before, abs=2e-3)


def test_rest_works_from_random_start_poses():
    rng, arrived = random.Random(4), 0
    for _ in range(40):
        robot, _ = sliding(random_pose_inside(rng, TABLE))
        for _ in range(50):  # as many commands as rest() sends in its 5 s
            robot.send_action(keyed(DEFAULTS.rest_pose))
        arrived += robot._goal == pytest.approx(DEFAULTS.rest_pose, abs=0.05)
    assert arrived >= 38  # with "hold": 34


def test_without_an_answer_in_time_the_command_is_held(monkeypatch):
    robot, fake = sliding(ABOVE)
    for _ in range(20):
        robot.send_action(keyed(PRESSED))
    before = dict(fake.position)
    monkeypatch.setattr(robot._slider, "target", lambda *args: None)
    robot.send_action(keyed(PRESSED | {"shoulder_pan": 0.5, "shoulder_lift": 1.0}))
    assert robot.last_held
    assert fake.position == before


def test_a_command_takes_well_below_one_period():
    rng, times = random.Random(5), []
    for name in ("table", "box"):
        robot, _ = sliding(random_pose_inside(rng, WORKSPACES[name]), WORKSPACES[name])
        for _ in range(100):
            action = keyed(random_pose(rng))
            begin = time.perf_counter()
            robot.send_action(action)
            times.append(time.perf_counter() - begin)
    assert sorted(times)[int(0.95 * len(times))] < 1 / 30


# --- The brake: slowing down near the edge ---------------------------------------------------------------------------


def room(q, workspace):
    """How far every point is from every bound."""
    arm = ArmPoints()
    return -WorkspaceSlider(replace(DEFAULTS, workspace=workspace), arm)._outside(np.array([q[j] for j in JOINTS]))


@pytest.mark.parametrize("hz", [30, 60])
@pytest.mark.parametrize("name", ["table", "reach"])
def test_a_command_takes_at_most_15_percent_of_the_distance_left(name, hz):
    rng, workspace = random.Random(6), WORKSPACES[name]
    share = 1 - 0.85 ** (30 / hz)
    for _ in range(6):
        robot, fake = sliding(random_pose_inside(rng, workspace), workspace, brake=True, control_hz=hz)
        for _ in range(3):
            request = keyed(random_pose(rng))
            for _ in range(15):
                before = room(fake.position, workspace)
                robot.send_action(request)
                assert (room(fake.position, workspace) >= before * (1 - share) - 1e-9).all()


def test_braking_is_about_the_same_at_30_and_60_hz():
    heights = {}
    for hz in (30, 60):
        robot, fake = sliding(ABOVE, brake=True, control_hz=hz)
        heights[hz] = []
        for i in range(hz):
            t = min(1.0, (i + 1) / hz / 0.2)  # the leader goes down in 0.2 s
            robot.send_action(keyed({j: ABOVE[j] + t * (PRESSED[j] - ABOVE[j]) for j in JOINTS}))
            heights[hz].append(lowest_point(fake.position))
    assert heights[30] == pytest.approx(heights[60][1::2], abs=5e-3)
    assert TABLE.z_min <= heights[30][-1] < TABLE.z_min + 1e-3
    assert np.diff(heights[30]).max() < 1e-4  # no bounce


def test_near_the_edge_the_joints_are_slow_but_moving_away_is_not():
    robot, fake = sliding(ABOVE, brake=True)
    for _ in range(60):
        robot.send_action(keyed(PRESSED))
    before = dict(fake.position)
    robot.send_action(keyed(PRESSED | {"shoulder_pan": 1.0}))  # along the table
    assert 0.02 < fake.position["shoulder_pan"] - before["shoulder_pan"] < 0.05  # 1 rad/s at 30 Hz, not max_step
    before = dict(fake.position)
    robot.send_action(keyed(before | {"shoulder_lift": before["shoulder_lift"] - 1.0}))  # straight up
    assert fake.position["shoulder_lift"] == pytest.approx(before["shoulder_lift"] - DEFAULTS.max_step["shoulder_lift"])


def test_the_brake_is_off_by_default_and_at_0():
    limits = replace(DEFAULTS, workspace_limit=WorkspaceLimit("slide", 0.0, touch_depth=0.0))
    robots = [SafeFollower(FakeFollower(start=ABOVE), limits, brake=True), sliding(ABOVE)[0]]
    for robot in robots:
        robot.connect()
    for _ in range(5):
        first, second = (robot.send_action(keyed(PRESSED)) for robot in robots)
        assert first == second
    assert robots[1]._slider.brake == 0.0


def test_a_search_that_runs_out_of_time_searches_a_smaller_step_next(monkeypatch):
    robot, _ = sliding(ABOVE, brake=True)
    slider, start = robot._slider, dict(ABOVE)
    wanted = PRESSED | {"shoulder_pan": 0.5}
    for _ in range(3):
        slider.target(start, wanted, budget_s=0.0)
    assert slider._reach == 1 / 8
    slider.target(start, wanted, budget_s=1.0)
    assert slider._reach == 1 / 4


# --- The touch: the fingertips may go a little past a bound ---------------------------------------------------------

TOUCH_DEPTH, TOUCH_SPEED = 0.01, 0.02


@pytest.mark.parametrize("hz", [30, 60])
@pytest.mark.parametrize("name", WORKSPACES)
def test_only_the_fingertips_go_past_a_bound_and_slowly(name, hz):
    rng, workspace, tips = random.Random(7), WORKSPACES[name], ArmPoints().fingertips
    past = 0
    for _ in range(3):
        robot, fake = sliding(random_pose_inside(rng, workspace), workspace, touch_depth=TOUCH_DEPTH, brake=True, control_hz=hz)
        for request in (keyed(random_pose(rng)), keyed(PRESSED)):
            for _ in range(4 * hz):
                before = -room(fake.position, workspace)
                robot.send_action(request)
                after = -room(fake.position, workspace)
                assert after[:, ~tips].max() <= 1e-6
                assert after.max() <= TOUCH_DEPTH + 1e-6
                deeper = after - np.maximum(before, 0)
                assert deeper[after > 0].max(initial=0.0) <= TOUCH_SPEED / hz + 1e-6
                past += after.max() > 1e-4
    assert past


def test_the_touch_is_off_without_the_brake_and_with_hold():
    for options in ({}, {"brake": True, "mode": "hold"}):
        robot, fake = sliding(ABOVE, touch_depth=TOUCH_DEPTH, **options)
        for _ in range(60):
            robot.send_action(keyed(PRESSED))
        assert lowest_point(fake.position) >= TABLE.z_min - 1e-6


def test_moving_fast_along_the_table_brings_the_fingertips_back_up():
    robot, fake = sliding(ABOVE, touch_depth=TOUCH_DEPTH, brake=True)
    for _ in range(90):
        robot.send_action(keyed(PRESSED))
    assert lowest_point(fake.position) == pytest.approx(TABLE.z_min - TOUCH_DEPTH, abs=1e-4)
    for i in range(20):  # about 30 cm/s
        robot.send_action(keyed(PRESSED | {"shoulder_pan": 0.04 * (i + 1)}))
        if i >= 8:
            assert lowest_point(fake.position) >= TABLE.z_min - 1e-6
    for _ in range(60):
        robot.send_action(keyed(PRESSED | {"shoulder_pan": 0.8}))
    assert lowest_point(fake.position) == pytest.approx(TABLE.z_min - TOUCH_DEPTH, abs=1e-4)


def test_near_the_table_the_gripper_closes_slowly_before_the_arm_is_lifted():
    robot, fake = sliding(ABOVE | {"gripper": 0.8}, touch_depth=TOUCH_DEPTH, brake=True)
    pressed = PRESSED | {"gripper": 0.8}
    for _ in range(90):
        robot.send_action(keyed(pressed))
    height, before = tip(fake.position)[2], fake.position["gripper"]
    robot.send_action(keyed(pressed | {"gripper": 0.0}))
    assert 0 < before - fake.position["gripper"] <= 1 / 30 + 1e-6
    assert tip(fake.position)[2] == pytest.approx(height, abs=2e-4)
    for _ in range(120):
        robot.send_action(keyed(pressed | {"gripper": 0.0}))
    assert fake.position["gripper"] == pytest.approx(0.0, abs=1e-3)


def test_load_reads_the_workspace_limit(tmp_path):
    path = tmp_path / "safety.json"
    path.write_text(json.dumps({"workspace_limit": {"mode": "hold"}}))
    assert SafetyLimits.load(path).workspace_limit == WorkspaceLimit("hold")
    path.write_text(json.dumps({"workspace": {"z_min": 0.02}}))  # written before the setting existed
    assert SafetyLimits.load(path).workspace_limit == WorkspaceLimit("slide", 0.15)
    path.write_text(json.dumps({"workspace_limit": {"brake": 0, "touch_depth": 0}}))
    assert SafetyLimits.load(path).workspace_limit == WorkspaceLimit("slide", 0.0, 0.0, 0.02)


@pytest.mark.parametrize("value", [{"mode": "bounce"}, {"mode": None}, {"speed": 1.0}, {"brake": 1}, {"brake": -0.1}, {"brake": "on"}, {"brake": True}, {"touch_depth": -0.01}, {"touch_depth": None}, {"touch_speed": 0}])
def test_load_rejects_an_invalid_workspace_limit(tmp_path, value):
    path = tmp_path / "safety.json"
    path.write_text(json.dumps({"workspace_limit": value}))
    with pytest.raises(ValueError, match="workspace_limit"):
        SafetyLimits.load(path)


# --- The rest pose: where disconnect() moves the arm before torque goes off -----------------------------------------

REST = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -1.5,
    "elbow_flex": 1.5,
    "wrist_flex": 0.9,
    "wrist_roll": -1.5,
    "gripper": 0.0,
}
RESTING = replace(LIMITS, rest_pose=REST)
FAST = 1000.0  # Hz: rest() in the unit tests without waiting


class StuckFollower(FakeFollower):
    """Takes every command but never moves, like an arm blocked by an obstacle."""

    def get_observation(self):
        return {f"{joint}.pos": 0.0 for joint in JOINTS}


def resting(fake, limits=RESTING):
    robot = SafeFollower(fake, limits)
    robot.connect()
    return robot


def fast_rest(monkeypatch):
    """Make disconnect()'s rest() run without waiting between commands."""
    monkeypatch.setattr("so101.safety.REST_HZ", FAST)


def failing(error):
    def raise_it():
        raise error

    return raise_it


def test_rest_reaches_the_pose_in_steps_of_at_most_max_step(fake):
    robot = resting(fake)
    assert robot.rest(hz=FAST)
    assert fake.position == pytest.approx(REST)
    assert len(fake.sent) == math.ceil(1.5 / STEP)  # elbow_flex and shoulder_lift travel the farthest
    for joint in JOINTS:
        values = [0.0] + [action[f"{joint}.pos"] for action in fake.sent]
        assert all(abs(b - a) <= STEP + 1e-12 for a, b in itertools.pairwise(values)), joint


def test_rest_sends_nothing_when_already_at_rest():
    fake = FakeFollower(start={joint: value + 0.04 for joint, value in REST.items()})
    assert resting(fake).rest(tolerance=0.05, hz=FAST)
    assert fake.sent == []


def test_rest_goes_through_the_workspace_hold():
    fake = FakeFollower()
    limits = replace(RESTING, workspace=Workspace(z_min=0.15))  # the folded pose puts the gripper near the table
    assert not resting(fake, limits).rest(timeout_s=0.05, hz=FAST)
    arm = ArmPoints()
    for action in fake.sent:
        q = fake.position | {k[:-4]: v for k, v in action.items()}
        assert limits.workspace.arm_excess(arm.positions(q), arm.points) == 0


def test_rest_stops_at_the_timeout_with_a_warning(caplog):
    fake = StuckFollower()
    robot = resting(fake)
    start = time.monotonic()
    with caplog.at_level(logging.WARNING, logger="so101.safety"):
        assert robot.rest(timeout_s=0.1, hz=100) is False
    elapsed = time.monotonic() - start
    assert 0.1 <= elapsed < 0.5
    assert 5 <= len(fake.sent) <= 15  # ~10 commands at 100 Hz, not a busy loop
    assert "Did not reach the rest pose within 0.1 s" in caplog.text
    assert "elbow_flex" in caplog.text


def test_rest_without_a_rest_pose_does_nothing(safe, fake):
    assert safe.rest(hz=FAST) is False
    assert fake.sent == []


def test_rest_before_connect_raises(fake):
    with pytest.raises(RuntimeError, match="connect"):
        SafeFollower(fake, RESTING).rest()


def test_disconnect_moves_to_rest_then_disconnects(fake, monkeypatch):
    robot = resting(fake)
    fast_rest(monkeypatch)
    robot.disconnect()
    assert fake.sent and fake.position == pytest.approx(REST)
    assert not fake.is_connected


def test_disconnect_without_rest_skips_the_move(fake):
    robot = resting(fake)
    robot.disconnect(rest=False)
    assert fake.sent == []
    assert not fake.is_connected


def test_a_failing_bus_is_logged_and_the_robot_still_disconnects(fake, caplog):
    robot = resting(fake)
    fake.get_observation = failing(ConnectionError("no status packet"))
    with caplog.at_level(logging.ERROR, logger="so101.safety"):
        robot.disconnect()
    assert not fake.is_connected
    assert "Could not move to the rest pose (ConnectionError: no status packet)" in caplog.text


def test_ctrl_c_during_the_rest_move_still_disconnects(fake):
    robot = resting(fake)
    fake.get_observation = failing(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        robot.disconnect()
    assert not fake.is_connected


def test_context_manager_rests_on_exit(fake, monkeypatch):
    fast_rest(monkeypatch)
    with SafeFollower(fake, RESTING):
        pass
    assert fake.position == pytest.approx(REST)
    assert not fake.is_connected


def test_default_rest_pose_is_inside_the_limits_and_the_workspace():
    limits = SafetyLimits.defaults()
    assert set(limits.rest_pose) == set(JOINTS)
    assert limits.workspace.arm_excess(ArmPoints().positions(limits.rest_pose)) == 0.0


@pytest.mark.parametrize(
    ("pose", "match"),
    [
        ({joint: 0.0 for joint in JOINTS if joint != "gripper"}, "missing joints \\['gripper'\\]"),
        (REST | {"elbow": 0.0}, "unknown joints \\['elbow'\\]"),
        (REST | {"elbow_flex": 2.5}, "rest_pose.elbow_flex: 2.5 is outside joint_limits.elbow_flex"),
        (REST | {"gripper": float("nan")}, "rest_pose.gripper: expected a finite number"),
        (REST | {"gripper": "0"}, "rest_pose.gripper: expected a finite number"),
    ],
)
def test_limits_reject_a_bad_rest_pose(pose, match):
    with pytest.raises(ValueError, match=match):
        replace(LIMITS, rest_pose=pose)


def test_limits_reject_a_rest_pose_that_is_not_a_mapping():
    with pytest.raises(TypeError, match="rest_pose: expected"):
        replace(LIMITS, rest_pose=[0.0] * 6)


@pytest.mark.parametrize(
    "user",
    [
        {"rest_pose": {"shoulder_pan": 0.0}},  # not filled from the defaults: a pose is used as a whole
        {"rest_pose": {joint: 0.0 for joint in JOINTS} | {"elbow_flex": 3.0}},
        {"joint_limits": {"elbow_flex": [-1.0, 1.0]}},  # the default rest pose (elbow 1.55) is now outside
    ],
)
def test_load_rejects_a_bad_rest_pose_naming_the_file(tmp_path, user):
    path = tmp_path / "safety.json"
    path.write_text(json.dumps(user))
    with pytest.raises(ValueError, match="Invalid safety limits in .*safety.json: rest_pose"):
        SafetyLimits.load(path)


def test_load_reads_the_rest_pose(tmp_path):
    path = tmp_path / "safety.json"
    path.write_text(json.dumps({"rest_pose": REST}))
    assert SafetyLimits.load(path).rest_pose == REST


def test_a_task_workspace_keeps_the_rest_pose():
    assert RESTING.with_workspace(Workspace(z_min=0.05)).rest_pose == REST


def test_save_rest_pose_stores_it_and_keeps_the_other_settings(tmp_path):
    path = tmp_path / "safety.json"
    path.write_text(json.dumps({"max_step": {"gripper": 0.2}}))
    measured = REST | {"wrist_flex": 0.91234}
    stored, moved = save_rest_pose(measured, path)
    assert stored == REST | {"wrist_flex": 0.912} and moved == []
    data = json.loads(path.read_text())
    assert data["max_step"] == {"gripper": 0.2}
    assert SafetyLimits.load(path).rest_pose == stored


def test_save_rest_pose_moves_joints_outside_the_soft_limits_inside(tmp_path):
    path = tmp_path / "safety.json"
    lower = SafetyLimits.load(path).joint_limits["shoulder_lift"][0]
    stored, moved = save_rest_pose(REST | {"shoulder_lift": -1.745}, path)  # on the mechanical stop
    assert moved == ["shoulder_lift"]
    assert stored["shoulder_lift"] == pytest.approx(lower + 0.02)
    assert SafetyLimits.load(path).rest_pose == stored


def test_save_rest_pose_rejects_a_missing_joint(tmp_path):
    with pytest.raises(KeyError):
        save_rest_pose({"shoulder_pan": 0.0}, tmp_path / "safety.json")

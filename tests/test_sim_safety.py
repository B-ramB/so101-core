"""SafeFollower around MujocoFollower: unsafe inputs never move the sim arm past the soft limits.

Needs the `sim` extra and the URDFs, like test_sim_follower.py; the model is generated into a temp dir.

The arm runs in `so101.xml` (no floor, no box): SafeFollower limits joint targets, not collisions, and in scene_box.xml
the box stops the arm long before the soft limits. The joint-limit tests turn the workspace off (the default z_min holds
the elbow long before its soft limit); the workspace tests use the defaults.
"""

import itertools
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import least_squares

from so101.conventions import JOINTS
from so101.kinematics import ArmPoints
from so101.safety import SafeFollower, SafetyLimits, UnsafeActionError, Workspace, WorkspaceLimit
from so101.utils.paths import CONFIG_DIR_NAME, find_project_root

pytest.importorskip("mujoco")
import mujoco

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


def tip_pose(arm, q, at, approach):
    """The joints that put the gripper tip `at` (x, y, z), pointing along `approach`, near `q`."""
    lower, upper = np.array([DEFAULTS.joint_limits[joint] for joint in JOINTS[:-1]]).T

    def error(joints):
        frame = arm.link_frames(dict(zip(JOINTS, [*joints, q[5]], strict=True)))["gripper_frame_link"]
        near = (joints - q[:5]) * 0.003
        return np.concatenate([(frame[:3, 3] - at) * 50, frame[:3, 2] - approach, [joints[4] - q[4]], near])

    begin = np.clip(q[:5], lower + 1e-6, upper - 1e-6)
    return np.append(least_squares(error, begin, bounds=(lower, upper), max_nfev=30).x, q[5])


def leader_path(arm, points, speed, pitch, roll):
    """Joint positions at CONTROL_HZ for a leader whose tip goes along `points` at `speed` (m/s)."""
    path = [np.array(points[0])] * CONTROL_HZ
    for a, b in itertools.pairwise(points):
        steps = max(1, int(np.ceil(np.linalg.norm(np.subtract(b, a)) / speed * CONTROL_HZ)))
        path += list(np.linspace(a, b, steps + 1)[1:])
    path += [np.array(points[-1])] * (3 * CONTROL_HZ // 2)
    q, joints = np.array([0.0, 0.2, -0.1, 1.4, roll, 0.3]), []
    for i, at in enumerate(path):
        if i == 0 or not np.array_equal(at, path[i - 1]):
            around = np.arctan2(at[1], at[0] - 0.039)  # the shoulder_pan axis is at x = 0.039
            forward = np.array([np.cos(around), np.sin(around), 0.0])
            q = tip_pose(arm, q, at, np.sin(pitch) * forward - np.array([0, 0, np.cos(pitch)]))
        joints.append(q)
    return joints


def touching(depth, **bounds):
    """The default limits with another `touch_depth`, and other workspace bounds when given."""
    workspace = Workspace(**bounds) if bounds else DEFAULTS.workspace
    return replace(DEFAULTS, workspace=workspace, workspace_limit=WorkspaceLimit("slide", touch_depth=depth))


def drag(model_dir, monkeypatch, path, brake, touch_depth=0.0):
    """Send `path` and return the hardest contact with the floor (N): at a fingertip, and anywhere else.

    Every physics step is checked, not just one per command: a touch can be shorter than that.
    """
    arm = ArmPoints()
    sim = MujocoFollower(control_hz=CONTROL_HZ, urdf=URDF, dest=model_dir)  # the default scene has the floor
    robot = SafeFollower(sim, touching(touch_depth), brake=brake)
    robot.connect()
    box = sim.model.joint("box").qposadr[0]
    sim.data.qpos[box : box + 3] = [-0.5, 0.5, 0.015]  # out of the way
    floor, box_body = sim.model.geom("floor").id, sim.model.body("box").id
    tips = {arm.points[name].link: np.array(arm.points[name].offset) for name in ("fixed_jaw_tip", "moving_jaw_tip")}
    hardest = {"tip": 0.0, "other": 0.0}
    step = mujoco.mj_step

    def checked_step(model, data, nstep=1):
        for _ in range(nstep):
            step(model, data)
            forces = {"tip": 0.0, "other": 0.0}
            for i, contact in enumerate(data.contact):
                if floor not in contact.geom:
                    continue
                body = model.geom_bodyid[contact.geom[0] if contact.geom[1] == floor else contact.geom[1]]
                if body == box_body:
                    continue
                offset = tips.get(model.body(body).name)
                at = data.xmat[body].reshape(3, 3).T @ (contact.pos - data.xpos[body])
                force = np.zeros(6)
                mujoco.mj_contactForce(model, data, i, force)
                forces["tip" if offset is not None and np.linalg.norm(at - offset) < 0.03 else "other"] += force[0]
            for kind, value in forces.items():
                hardest[kind] = max(hardest[kind], value)

    with monkeypatch.context() as patch:
        patch.setattr(mujoco, "mj_step", checked_step)
        for q in path:
            robot.send_action({f"{joint}.pos": float(value) for joint, value in zip(JOINTS, q, strict=True)})
    observed = robot.get_observation()
    robot.disconnect(rest=False)
    return hardest, arm.positions(observed)["gripper_frame"]


DRAGS = [((0.18, 0.0), (0.32, 0.0)), ((0.32, 0.0), (0.18, 0.0)), ((0.24, -0.12), (0.24, 0.12))]
PITCHES, ROLLS = (-0.5, 0.0, 0.6), (0.0, 1.2, -1.57)


def drag_path(arm, direction, pitch, roll, speed):
    """Down from 10 cm to 3 cm below the table, and then along it."""
    a, b = DRAGS[direction]
    return leader_path(arm, [(*a, 0.10), (*a, -0.03), (*b, -0.03)], speed, PITCHES[pitch], ROLLS[roll])


@pytest.mark.parametrize("speed", [0.1, 0.3, 0.6, 0.9])
def test_dragging_along_the_table_does_not_hit_it(model_dir, monkeypatch, speed):
    """Out, in and sideways, with every gripper pitch, and every wrist rotation once per direction and per pitch."""
    arm = ArmPoints()
    for direction in range(3):
        for pitch in range(3):
            path = drag_path(arm, direction, pitch, (direction + pitch) % 3, speed)
            hardest, end = drag(model_dir, monkeypatch, path, brake=True)
            assert hardest["other"] == 0.0, (direction, pitch)
            assert hardest["tip"] < 10.0, (direction, pitch)
            # It gets there: standing still doesn't touch the table either.
            assert np.linalg.norm(end[:2] - DRAGS[direction][1]) < 0.03, (direction, pitch)


@pytest.mark.parametrize("speed", [0.1, 0.3, 0.6, 0.9])
def test_dragging_does_not_touch_the_table_when_the_fingertips_may(model_dir, monkeypatch, speed):
    arm = ArmPoints()
    for direction in range(3):
        path = drag_path(arm, direction, direction, 0, speed)
        moving = [i for i in range(1, len(path)) if not np.array_equal(path[i], path[i - 1])][-1]
        hardest, _ = drag(model_dir, monkeypatch, path[: moving + 1], brake=True, touch_depth=0.01)
        assert hardest["other"] == 0.0, direction
        assert hardest["tip"] < 10.0, direction


# from, to (m, past the bound), how far the gripper points up from straight down, and the bound
WALLS = {
    "x_max": ((0.24, 0.0, 0.12), (0.36, 0.0, 0.12), 0.8, 0.32),
    "y_max": ((0.22, 0.0, 0.12), (0.22, 0.20, 0.12), 0.8, 0.15),
    "z_max": ((0.25, 0.0, 0.24), (0.25, 0.0, 0.36), 2.2, 0.30),
    "r_max": ((0.20, 0.10, 0.12), (0.30, 0.15, 0.12), 0.8, 0.30),
}


@pytest.mark.parametrize("speed", [0.1, 0.3, 0.6])
@pytest.mark.parametrize("bound", WALLS)
def test_pushing_into_a_wall_is_like_pushing_into_the_table(model_dir, bound, speed):
    begin, end, pitch, value = WALLS[bound]
    arm = ArmPoints()
    path = leader_path(arm, [begin, end], speed, pitch, 0.0)
    limits = touching(0.01, **{bound: value})
    robot = SafeFollower(MujocoFollower(control_hz=CONTROL_HZ, scene=SCENE, urdf=URDF, dest=model_dir), limits, brake=True)
    robot.connect()
    targets, measured = [], []
    for q in path:
        robot.send_action({f"{joint}.pos": float(value) for joint, value in zip(JOINTS, q, strict=True)})
        for poses, q_now in ((targets, robot._goal), (measured, robot.get_observation())):
            x, y, z = arm.position_array(q_now).T
            poses.append({"x_max": x, "y_max": y, "z_max": z, "r_max": np.hypot(x, y)}[bound] + arm.radii - value)
    robot.disconnect(rest=False)
    for poses, slack, fastest in ((targets, 1e-6, 0.0201), (measured, 1e-3, 0.06)):
        past = np.array(poses)[CONTROL_HZ:]
        assert past[:, ~arm.fingertips].max() <= slack
        tips = past[:, arm.fingertips].max(axis=1)
        assert tips.max() <= 0.01 + slack
        towards = np.diff(tips)[tips[1:] > 0]
        assert towards.max(initial=0.0) * CONTROL_HZ <= fastest


@pytest.mark.parametrize("height", [0.01, 0.015, 0.02, 0.03])
def test_a_flat_block_is_picked_up_from_the_table(model_dir, height):
    arm, opened, closed = ArmPoints(), 0.8, -0.1
    at = np.array([0.279, 0.0])
    limits = touching(0.01)

    def leader(z, offset):
        q = np.array([0.0, 0.2, -0.1, 1.4, 0.0, opened])
        return tip_pose(arm, q, np.append(at + offset, z), np.array([0.0, 0.0, -1.0]))

    # Put the middle between the jaws, closed to about the width of the block, above the block.
    offset = np.zeros(2)
    for _ in range(4):
        positions = arm.positions(dict(zip(JOINTS, [*leader(-0.01, offset)[:5], 0.25], strict=True)))
        offset += at - (positions["fixed_jaw_tip"] + positions["moving_jaw_tip"])[:2] / 2
    down = [leader(z, offset) for z in np.arange(0.08, -0.0101, -0.1 / CONTROL_HZ)]
    path = [down[0]] * 40 + down + [down[-1]] * 36
    path += [np.append(down[-1][:5], g) for g in np.linspace(opened, closed, 20)] + [np.append(down[-1][:5], closed)] * 40
    path += [np.append(q[:5], closed) for q in reversed(down)] + [np.append(down[0][:5], closed)] * 15

    sim = MujocoFollower(control_hz=CONTROL_HZ, urdf=URDF, dest=model_dir)
    robot = SafeFollower(sim, limits, brake=True)
    robot.connect()
    geom, box = sim.model.geom("box").id, sim.model.joint("box").qposadr[0]
    sim.model.geom_size[geom] = [0.01, 0.01, height / 2]
    sim.data.qpos[box : box + 7] = [*at, height / 2, 1, 0, 0, 0]
    heights = []
    for q in path:
        robot.send_action({f"{joint}.pos": float(value) for joint, value in zip(JOINTS, q, strict=True)})
        heights.append(arm.position_array(robot.get_observation())[arm.fingertips, 2].min())
    lifted = sim.data.qpos[box + 2]
    robot.disconnect(rest=False)
    assert lifted > 0.04
    low = np.array(heights)
    down_speed = -np.diff(low)[low[1:] < 0.01] * CONTROL_HZ
    assert down_speed.max() < 0.025  # the first touch is slow


def test_without_the_brake_a_fast_drag_hits_the_table(model_dir, monkeypatch):
    """The drag test above can see a contact."""
    hardest, _ = drag(model_dir, monkeypatch, drag_path(ArmPoints(), 2, 1, 0, 0.6), brake=False)
    assert hardest["tip"] > 10.0


def test_a_fast_descent_does_not_bounce_at_the_edge(model_dir):
    arm = ArmPoints()
    path = leader_path(arm, [(0.25, 0.0, 0.10), (0.25, 0.0, -0.03)], 0.3, 0.0, 0.0)
    path += [path[-1]] * CONTROL_HZ
    robot = SafeFollower(MujocoFollower(control_hz=CONTROL_HZ, scene=SCENE, urdf=URDF, dest=model_dir), touching(0.0), brake=True)
    robot.connect()
    heights = []
    for q in path:
        robot.send_action({f"{joint}.pos": float(value) for joint, value in zip(JOINTS, q, strict=True)})
        positions = arm.positions(robot.get_observation())
        heights.append(min(p[2] - arm.points[name].radius for name, p in positions.items()))
    robot.disconnect(rest=False)
    z_min = DEFAULTS.workspace.z_min
    near = np.array(heights[CONTROL_HZ:])
    near = near[np.argmax(near < z_min + 0.01) :]  # from the first time within 1 cm of the edge
    assert near.min() > z_min - 1e-3
    assert np.diff(near).max() < 5e-4
    assert near[-1] < z_min + 1e-3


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

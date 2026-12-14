"""so101.viz.rerun_arm.Visualizer: per joint command, sent and measured, their velocities, and reported velocity and
effort, checked by reading the .rrd file back (no viewer)."""

import collections
import math

import pytest
import rerun as rr

from so101.conventions import JOINTS
from so101.description import RobotDescription
from so101.utils.paths import CONFIG_DIR_NAME, KINEMATICS_DEFAULTS_PATH, find_project_root
from so101.viz.rerun_arm import TIME, Visualizer

URDF_DIR = find_project_root() / CONFIG_DIR_NAME / "urdf"


def series(path) -> dict[str, list[tuple[float, float]]]:
    """{entity: [(time in s, value), ...]} for every scalar series in the .rrd file, in time order."""
    found = collections.defaultdict(list)
    for chunk in rr.chunk.RrdReader(path).stream().to_chunks():
        batch = chunk.to_record_batch()
        if "Scalars:scalars" not in batch.schema.names or TIME not in batch.schema.names:
            continue  # static (series styles) or not a scalar
        nanoseconds = batch.column(TIME).cast("int64").to_pylist()
        values = batch.column("Scalars:scalars").to_pylist()
        found[chunk.entity_path] += [(ns / 1e9, v[0]) for ns, v in zip(nanoseconds, values, strict=True)]
    return {entity: sorted(points) for entity, points in found.items()}


def entities(path) -> set[str]:
    return {chunk.entity_path for chunk in rr.chunk.RrdReader(path).stream().to_chunks()}


def visualizer(tmp_path, **kwargs) -> tuple[Visualizer, object]:
    path = tmp_path / "steps.rrd"
    return Visualizer(show_urdf=False, spawn=False, save=path, **kwargs), path


def pos(**joints) -> dict[str, float]:
    return {f"{joint}.pos": value for joint, value in joints.items()}


def test_needs_somewhere_to_send_the_recording():
    with pytest.raises(ValueError, match="nowhere to send"):
        Visualizer(show_urdf=False, spawn=False)


def test_command_sent_and_measured_with_their_velocities(tmp_path):
    vis, path = visualizer(tmp_path)
    for i in range(4):  # command ramps at 1 rad/s, SafeFollower forwards at most 0.05 rad per step, the arm lags
        t = 0.1 * i
        vis.log_step(pos(wrist_flex=0.08 * i), pos(wrist_flex=0.1 * i), pos(wrist_flex=0.05 * i), t=t)
    vis.close()

    data = series(path)
    root = "/joints/wrist_flex"
    assert [v for _, v in data[f"{root}/position/command"]] == pytest.approx([0.0, 0.1, 0.2, 0.3])
    assert [v for _, v in data[f"{root}/position/sent"]] == pytest.approx([0.0, 0.05, 0.1, 0.15])
    assert [t for t, _ in data[f"{root}/position/measured"]] == pytest.approx([0.0, 0.1, 0.2, 0.3])
    # Finite differences, from the second step on.
    assert [v for _, v in data[f"{root}/velocity/command"]] == pytest.approx([1.0, 1.0, 1.0])
    assert [v for _, v in data[f"{root}/velocity/sent"]] == pytest.approx([0.5, 0.5, 0.5])
    assert [v for _, v in data[f"{root}/velocity/measured"]] == pytest.approx([0.8, 0.8, 0.8])
    assert [t for t, _ in data[f"{root}/velocity/command"]] == pytest.approx([0.1, 0.2, 0.3])
    # Only the joints in the action and observation; nothing reported without .vel / .effort keys.
    assert not any(entity.startswith("/joints/shoulder_pan/position") for entity in data)
    assert not any(entity.endswith("/reported") for entity in data)


def test_reported_velocity_and_effort_and_the_effort_tab(tmp_path):
    vis, path = visualizer(tmp_path)
    observation = pos(elbow_flex=0.2) | {"elbow_flex.vel": 1.5, "elbow_flex.effort": -2.94}
    vis.log_step(pos(elbow_flex=0.1), pos(elbow_flex=0.3), t=0.0)
    assert not vis._effort
    vis.log_step(observation, pos(elbow_flex=0.3), t=0.1)
    assert vis._effort  # the Effort tab is shown from the first reported effort on
    vis.close()

    data = series(path)
    assert data["/joints/elbow_flex/velocity/reported"] == [(pytest.approx(0.1), 1.5)]
    assert data["/joints/elbow_flex/effort/reported"] == [(pytest.approx(0.1), -2.94)]


def test_a_clock_that_goes_back_continues_the_timeline(tmp_path):
    """A sim reset restarts its clock: the timeline goes on, and no velocity is computed across the reset."""
    vis, path = visualizer(tmp_path)
    for t, q in [(0.0, 0.0), (0.1, 0.1), (0.2, 0.2), (0.0, 1.0), (0.1, 1.1)]:  # reset after t = 0.2
        vis.log_step(pos(shoulder_pan=q), {}, t=t)
    vis.close()

    data = series(path)
    assert [t for t, _ in data["/joints/shoulder_pan/position/measured"]] == pytest.approx([0.0, 0.1, 0.2, 0.2, 0.3])
    velocity = data["/joints/shoulder_pan/velocity/measured"]
    assert [t for t, _ in velocity] == pytest.approx([0.1, 0.2, 0.3])  # none at the reset
    assert [v for _, v in velocity] == pytest.approx([1.0, 1.0, 1.0])


def test_wall_clock_by_default(tmp_path):
    vis, path = visualizer(tmp_path)
    vis.log_step(pos(gripper=0.0), {})
    vis.log_step(pos(gripper=0.0), {})
    vis.close()
    (t0, _), (t1, _) = series(path)["/joints/gripper/position/measured"]
    assert t0 == 0.0 and 0.0 < t1 < 1.0


def test_extra_views_share_the_recording(tmp_path):
    """A control loop adds what only it knows to the same recording, at the time `log_step` set."""
    import rerun.blueprint as rrb

    vis, path = visualizer(tmp_path, extra_views=[rrb.TimeSeriesView(origin="/policy", name="Policy")])
    vis.log_step(pos(wrist_roll=0.0), {}, t=0.5)
    vis.recording.log("policy/action/wrist_roll", rr.Scalars(0.25))
    vis.close()
    assert series(path)["/policy/action/wrist_roll"] == [(pytest.approx(0.5), 0.25)]


@pytest.mark.sim
def test_arm_models_and_series_styles(tmp_path, monkeypatch):
    """With the URDFs: the follower model follows the measured joints, the leader model the command."""
    if not (URDF_DIR / "so101_new_calib.urdf").exists():
        pytest.skip(f"no URDF in {URDF_DIR}; run `uv run so101-fetch-urdfs`")
    # The test SO101_HOME has no URDFs: use this repo's.
    description = RobotDescription(
        URDF_DIR / "so101_new_calib.urdf", URDF_DIR / "so101_leader_new_calib.urdf", KINEMATICS_DEFAULTS_PATH
    )
    path = tmp_path / "arms.rrd"
    vis = Visualizer(spawn=False, save=path, description=description)
    measured = {f"{joint}.pos": 0.1 for joint in JOINTS}
    vis.log_step(measured, {f"{joint}.pos": 0.2 for joint in JOINTS}, measured, t=0.0)
    vis.close()

    logged = entities(path)
    for joint in JOINTS:
        assert f"/follower/joint_transforms/{joint}" in logged
        assert f"/joints/{joint}/effort/reported" in logged  # its style, logged up front
    if vis.leader_model is not None:
        assert "/leader/joint_transforms/shoulder_pan" in logged
    assert math.isclose(series(path)["/joints/elbow_flex/position/command"][0][1], 0.2)


def test_teleop_passes_what_safefollower_sent():
    """run_teleop_loop gives the visualizer `send_action`'s return value: SafeFollower's cut shows."""
    from so101.cli.teleop import run_teleop_loop
    from so101.safety import SafeFollower, SafetyLimits

    class Follower:
        is_connected = False

        def connect(self):
            self.is_connected = True

        def disconnect(self):
            self.is_connected = False

        def get_observation(self):
            return {f"{joint}.pos": 0.0 for joint in JOINTS}

        def send_action(self, action):
            return dict(action)

    class Leader(Follower):
        def get_action(self):
            return {"wrist_flex.pos": 1.0}  # far: SafeFollower moves at most max_step

    class Last:
        def log_step(self, obs, action, sent=None, t=None):
            self.action, self.sent = action, sent

    limits = SafetyLimits.defaults()
    last = Last()
    run_teleop_loop(SafeFollower(Follower(), limits), Leader(), control_hz=1000, visualizer=last, max_steps=1)
    assert last.action == {"wrist_flex.pos": 1.0}
    assert last.sent == {"wrist_flex.pos": pytest.approx(limits.max_step["wrist_flex"])}

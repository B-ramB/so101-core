"""so101.viz.workspace: the workspace of SafeFollower in Rerun, checked by reading the .rrd file back (no viewer)."""

import json
import os
from dataclasses import replace

import numpy as np
import pytest
import rerun as rr

from so101.conventions import JOINTS
from so101.kinematics import ArmPoints
from so101.safety import SafeFollower, SafetyLimits, Workspace, WorkspaceLimit
from so101.viz.rerun_arm import Visualizer
from so101.viz.workspace import POINT_COLORS, SHEET, LiveLimits, WorkspaceView, braking_distance, layers

DEFAULTS = SafetyLimits.defaults()
TABLE = Workspace(z_min=0.01)
BOX = Workspace(x_min=-0.2, x_max=0.33, y_min=-0.2, y_max=0.2, z_min=0.01, z_max=0.4)
REACH = Workspace(z_min=0.01, r_min=0.1, r_max=0.3)
# The gripper points down with its tip 5 cm above the table, and with the leader 3 cm below the table.
ABOVE = dict(zip(JOINTS, (0.0, 0.24, -0.13, 1.46, 0.0, 0.3), strict=True))
PRESSED = ABOVE | {"shoulder_lift": 0.47, "elbow_flex": 0.15, "wrist_flex": 0.95}


class FakeFollower:
    def __init__(self, start):
        self.position, self.is_connected = dict(start), False

    def connect(self):
        self.is_connected = True

    def disconnect(self):
        self.is_connected = False

    def get_observation(self):
        return {f"{joint}.pos": value for joint, value in self.position.items()}

    def send_action(self, action):
        self.position |= {key.removesuffix(".pos"): value for key, value in action.items()}
        return dict(action)


def follower(workspace=TABLE, limit=None, start=ABOVE, **options):
    limits = replace(DEFAULTS, workspace=workspace, workspace_limit=limit or WorkspaceLimit())
    robot = SafeFollower(FakeFollower(start), limits, **options)
    robot.connect()
    return robot


def press(robot, times, request=PRESSED):
    for _ in range(times):
        robot.send_action({f"{joint}.pos": value for joint, value in request.items()})


def logged(path) -> dict[str, list[dict]]:
    """{entity: the rows logged to it, as {component: values}} for everything under /workspace."""
    found = {}
    for chunk in rr.chunk.RrdReader(path).stream().to_chunks():
        if chunk.entity_path.startswith("/workspace"):
            batch = chunk.to_record_batch()
            shapes = [name for name in batch.schema.names if ":" in name]  # not the row ids and timelines
            columns, count = {name: batch.column(name).to_pylist() for name in shapes}, batch.num_rows
            rows = [{name.split(":")[-1]: values[i] for name, values in columns.items()} for i in range(count)]
            found.setdefault(chunk.entity_path, []).extend(rows)
    return found


@pytest.fixture
def recording(tmp_path):
    stream = rr.RecordingStream("test")
    stream.save(str(tmp_path / "view.rrd"))
    stream.path = tmp_path / "view.rrd"
    return stream


def finish(recording):
    recording.flush(timeout_sec=5.0)
    recording.disconnect()
    return logged(recording.path)


# --- The shapes ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("workspace", "boxes", "cylinders"),
    [
        (TABLE, {"z_min"}, set()),
        (BOX, {"x_min", "x_max", "y_min", "y_max", "z_min", "z_max"}, set()),
        (REACH, {"z_min"}, {"r_min", "r_max"}),
        (TABLE.tightened(Workspace(z_min=0.05, r_max=0.4)), {"z_min"}, {"r_max"}),
        (Workspace(), set(), set()),
    ],
)
def test_only_the_bounds_that_are_set_are_drawn(workspace, boxes, cylinders):
    drawn = layers(workspace, 0.0, SHEET)
    assert set(drawn.boxes) == boxes
    assert set(drawn.cylinders) == cylinders


def test_the_layers_lie_against_their_bounds():
    inside, past = layers(BOX, 0.05, 0.0).boxes, layers(BOX, 0.0, 0.01).boxes
    for bound, outwards in (("x_max", 1), ("x_min", -1), ("z_min", -1), ("z_max", 1)):
        axis, value = "xyz".index(bound[0]), getattr(BOX, bound)
        assert sorted([value, value - outwards * 0.05]) == pytest.approx([inside[bound][i][axis] for i in (0, 1)])
        assert sorted([value, value + outwards * 0.01]) == pytest.approx([past[bound][i][axis] for i in (0, 1)])
    assert inside["x_max"][0][1:] == pytest.approx([-0.2, 0.01])  # it ends at the other bounds
    assert inside["x_max"][1][1:] == pytest.approx([0.2, 0.4])

    inside, past = layers(REACH, 0.05, 0.0).cylinders, layers(REACH, 0.0, 0.01).cylinders
    assert (inside["r_max"][0], past["r_max"][0]) == pytest.approx((0.25, 0.31))
    assert (inside["r_min"][0], past["r_min"][0]) == pytest.approx((0.15, 0.09))


def test_the_braking_zone_is_7_cm_at_30_cm_per_second():
    assert braking_distance(WorkspaceLimit()) == pytest.approx(0.0667, abs=1e-3)
    assert braking_distance(WorkspaceLimit(brake=0.0)) == 0.0


def test_the_zones_are_separate_entities(recording):
    WorkspaceView(replace(DEFAULTS, workspace=REACH), recording=recording).log(ABOVE)
    found = finish(recording)
    for zone in ("edge", "braking", "touch"):
        assert found[f"/workspace/{zone}/box"][-1]["labels"] == [f"z_min ({zone})"]
        assert found[f"/workspace/{zone}/cylinder"][-1]["labels"] == [f"r_max ({zone})", f"r_min ({zone})"]
    assert found["/workspace/edge/cylinder"][-1]["radii"] == pytest.approx([0.3, 0.1])
    points = found["/workspace/points"][-1]
    assert points["labels"] == list(ArmPoints().names)
    assert np.array(points["positions"]) == pytest.approx(ArmPoints().position_array(ABOVE), abs=1e-6)


@pytest.mark.parametrize("limit", [WorkspaceLimit("hold"), WorkspaceLimit(brake=0.0, touch_depth=0.0)])
def test_zones_that_are_off_are_not_drawn(recording, limit):
    WorkspaceView(replace(DEFAULTS, workspace_limit=limit), recording=recording)
    assert set(finish(recording)) == {"/workspace/edge/box"}


# --- What limited the command ---------------------------------------------------------------------------------------


def test_free_far_from_every_bound():
    robot = follower(brake=True)
    press(robot, 1, ABOVE | {"shoulder_pan": 0.05})
    status = robot.workspace_status()
    assert set(status.points.values()) == {"free"}
    assert (status.bound, status.point, status.slowed) == (None, None, frozenset())


def test_braking_then_touching_the_table():
    robot, tips = follower(brake=True), ArmPoints()
    fingertips = {name for name, tip in zip(tips.names, tips.fingertips, strict=True) if tip}
    press(robot, 3)
    status = robot.workspace_status()
    assert status.bound == "z_min" and status.slowed == {"z_min"}
    assert status.point in fingertips
    assert status.points[status.point] == "braking"

    press(robot, 100)
    status = robot.workspace_status()
    assert status.bound == "z_min"
    assert status.points[status.point] == "touching"
    assert {name for name, state in status.points.items() if state == "touching"} <= fingertips


def test_a_limit_without_the_touch_and_a_held_command():
    robot = follower(limit=WorkspaceLimit(touch_depth=0.0), brake=True)
    press(robot, 100)
    status = robot.workspace_status()
    assert (status.bound, status.points[status.point]) == ("z_min", "limit")

    robot = follower(limit=WorkspaceLimit("hold"))
    press(robot, 20)
    assert robot.last_held
    status = robot.workspace_status()
    assert status.bound == "z_min" and status.point is not None


def test_a_task_workspace_is_the_one_that_is_shown(tmp_path):
    path = tmp_path / "steps.rrd"
    robot = SafeFollower(FakeFollower(ABOVE), DEFAULTS, workspace=Workspace(z_min=0.03, r_max=0.4), brake=True)
    robot.connect()
    viz = Visualizer(show_urdf=False, spawn=False, save=path, safety=robot)
    for step in range(100):
        action = {f"{joint}.pos": value for joint, value in PRESSED.items()}
        sent = robot.send_action(action)
        viz.log_step(robot.get_observation(), action, sent, t=step / 30)
    viz.close()
    found = logged(path)
    box = found["/workspace/edge/box"][-1]
    assert box["centers"][0][2] + box["half_sizes"][0][2] == pytest.approx(0.03)
    assert found["/workspace/edge/cylinder"][-1]["radii"] == pytest.approx([0.4])
    # The table lights up while it slows the arm, and the fingertips on it get their colour.
    assert ["z_min (braking/active)"] in [row["labels"] for row in found["/workspace/braking/active/box"]]
    touching = int.from_bytes(bytes([*POINT_COLORS["touching"], 255]), "big")
    assert touching in found["/workspace/points"][-1]["colors"]


def test_without_safety_there_is_no_workspace(tmp_path):
    path = tmp_path / "steps.rrd"
    viz = Visualizer(show_urdf=False, spawn=False, save=path)
    viz.log_step({f"{joint}.pos": 0.0 for joint in JOINTS}, {}, t=0.0)
    viz.close()
    assert not logged(path)


# --- Editing safety.json while so101-view-urdf runs -----------------------------------------------------------------


def test_a_live_edit_changes_the_drawing_and_an_invalid_one_keeps_the_last(tmp_path, capsys, recording):
    path = tmp_path / "safety.json"

    def write(text, stamp):
        path.write_text(text)
        os.utime(path, ns=(stamp, stamp))

    write(json.dumps({"workspace": {"r_max": 0.4}}), 1)
    live = LiveLimits(path)
    view = WorkspaceView(live.limits, recording=recording)
    assert not live.reload_if_changed()

    write(json.dumps({"workspace": {"z_min": 0.05}}), 2)
    assert live.reload_if_changed()
    view.draw(live.limits)
    assert live.limits.workspace == Workspace(z_min=0.05)

    for stamp, text in ((3, '{"workspace": {"z_min": '), (4, '{"workspace": {"z_min": "high"}}')):
        write(text, stamp)
        assert not live.reload_if_changed()
        assert live.limits.workspace == Workspace(z_min=0.05)
        assert "Kept the last valid workspace" in capsys.readouterr().out
        assert not live.reload_if_changed()
        assert not capsys.readouterr().out  # once per change

    found = finish(recording)
    assert [row["radii"] for row in found["/workspace/edge/cylinder"]] == [pytest.approx([0.4]), []]  # r_max is gone

"""so101.hardware.table: measuring the table and the placement area with a fake limp follower (no hardware)."""

import json
from dataclasses import replace

import pytest
from scipy.optimize import brentq

from so101.conventions import JOINTS
from so101.hardware.table import PLACES, Spot, recommended_z_min, record_table, save_z_min, table_height, unevenness
from so101.kinematics import ArmPoints
from so101.placement import PlacementArea
from so101.safety import SafetyLimits, WorkspaceLimit

ARM = ArmPoints()
LIMITS = SafetyLimits.defaults()
SPOTS = [Spot(0.2, 0.0, 0.001), Spot(0.3, 0.0, 0.0034), Spot(0.3, 0.1, 0.002)]
FOLDED_UP = dict(zip(JOINTS, (0.0, 0.0, 0.0, -1.5, 0.0, 0.0), strict=True))  # the gripper points up


def resting_at(height, pan=0.0, elbow=0.3):
    """A pose with the closed gripper pointing down and its lowest point at `height` (m)."""

    def pose(lift):
        return dict(zip(JOINTS, (pan, lift, elbow, 1.5708 - lift - elbow, 0.0, 0.0), strict=True))

    def above(lift):
        return float((ARM.position_array(pose(lift))[:, 2] - ARM.radii).min()) - height

    return pose(brentq(above, -1.0, 0.8))


class LimpFollower:
    """Reports `poses` (radians), one per reading, and records the order of the calls."""

    def __init__(self, poses):
        self.poses, self.calls = list(poses), []

    def connect(self):
        self.calls.append("connect")

    def disable_torque(self):
        self.calls.append("disable_torque")

    def get_observation(self):
        self.calls.append("read")
        return {f"{joint}.pos": value for joint, value in self.poses.pop(0).items()}

    def disconnect(self):
        self.calls.append("disconnect")

    def wait(self, prompt):
        self.calls.append("wait")
        return ""


def measure(path, heights, answer=None, pans=(-0.5, 0.5, 0.5, -0.5, 0.0)):
    """Run `record_table` on spots of these `heights`; `answer` None accepts the default. Returns (z_min, the defaults)."""
    elbows = (0.6, 0.6, -0.3, -0.3, 0.3)
    follower = LimpFollower(map(resting_at, heights, pans, elbows))
    defaults = []

    def confirm(question, default):
        defaults.append(default)
        return default if answer is None else answer

    return record_table(follower, path, wait=follower.wait, confirm=confirm), defaults


def test_the_highest_spot_counts():
    assert table_height(SPOTS) == 0.0034
    assert unevenness(SPOTS) == pytest.approx(0.0024)
    assert recommended_z_min(0.0034, LIMITS) == pytest.approx(0.0134)
    no_touch = replace(LIMITS, workspace_limit=WorkspaceLimit(touch_depth=0.0))
    assert recommended_z_min(0.0034, no_touch) == pytest.approx(0.0134)  # 1 cm above it, not on it


def test_save_z_min_keeps_the_other_settings(tmp_path):
    path = tmp_path / "safety.json"
    path.write_text(json.dumps({"workspace": {"x_max": 0.4}, "max_step": {"gripper": 0.2}}))
    save_z_min(0.0134, path)
    assert json.loads(path.read_text()) == {"workspace": {"x_max": 0.4, "z_min": 0.0134}, "max_step": {"gripper": 0.2}}
    assert SafetyLimits.load(path).workspace.z_min == 0.0134


def test_stores_the_height_of_the_highest_spot(tmp_path):
    path = tmp_path / "safety.json"
    z_min, defaults = measure(path, (-0.002, -0.001, 0.0, 0.0012, 0.001))
    assert defaults == [True, True]
    assert z_min == pytest.approx(0.0112, abs=1e-4)
    assert SafetyLimits.load(path).workspace.z_min == z_min


def test_the_torque_goes_off_only_after_the_user_holds_the_arm(tmp_path):
    follower = LimpFollower([resting_at(0.0)] * len(PLACES))
    record_table(follower, tmp_path / "safety.json", wait=follower.wait, confirm=lambda question, default: False)
    readings = ["wait", "read"] * len(PLACES)
    assert follower.calls == ["connect", "wait", "disable_torque", *readings, "disconnect"]


def test_nothing_is_written_without_confirmation(tmp_path):
    path = tmp_path / "safety.json"
    path.write_text('{"workspace": {"z_min": 0.02}}')
    assert measure(path, [0.0] * 5, answer=False)[0] is None
    assert path.read_text() == '{"workspace": {"z_min": 0.02}}'
    with pytest.raises(FileNotFoundError):
        PlacementArea.load()


@pytest.mark.parametrize(
    ("heights", "warning"),
    [((0.0, 0.0, 0.0, 0.0, 0.006), "the spots differ a lot"), ([0.05] * 5, "more than 3 cm from the bottom")],
)
def test_a_doubtful_result_is_not_stored_by_default(tmp_path, capsys, heights, warning):
    z_min, defaults = measure(tmp_path / "safety.json", heights)
    assert (z_min, defaults) == (None, [False, True])
    assert warning in capsys.readouterr().out


def test_asks_again_when_a_fingertip_is_not_the_lowest_point(tmp_path, capsys):
    follower = LimpFollower([FOLDED_UP, *[resting_at(0.0)] * len(PLACES)])
    z_min = record_table(follower, tmp_path / "safety.json", follower.wait, confirm=lambda question, default: default)
    assert z_min == pytest.approx(0.01, abs=1e-4)
    assert follower.poses == []
    assert capsys.readouterr().out.count("Not measured") == 1


def test_disconnects_when_the_user_aborts(tmp_path):
    path, follower = tmp_path / "safety.json", LimpFollower([])
    path.write_text("{}")

    def abort(prompt):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        record_table(follower, path, wait=abort)
    assert follower.calls == ["connect", "disconnect"]
    assert path.read_text() == "{}"


def test_the_corners_become_the_placement_area(tmp_path):
    heights = (-0.002, -0.001, 0.0, 0.0012, 0.001)
    measure(tmp_path / "safety.json", heights)
    area = PlacementArea.load()
    assert sorted(z for _, _, z in area.corners) == pytest.approx(sorted(heights[:4]), abs=1e-4)
    near_left, far_left = (max((c for c in area.corners if c[1] > 0), key=lambda c: s * c[0]) for s in (-1, 1))
    assert near_left[0] < far_left[0] and near_left[1] < far_left[1]  # the same pan angle, further away
    middle = (ARM.position_array(resting_at(0.001))[:, :2]).mean(axis=0)
    assert area.contains(*middle)


def test_a_corner_beyond_the_joint_limits_is_not_stored_by_default(tmp_path, capsys):
    too_far = LIMITS.joint_limits["shoulder_pan"][1] + 0.05
    z_min, defaults = measure(tmp_path / "safety.json", [0.0] * 5, pans=(-0.5, 0.5, too_far, -0.5, 0.0))
    assert z_min is not None  # the height still counts
    assert defaults == [True, False]
    assert "shoulder_pan outside joint_limits" in capsys.readouterr().out
    with pytest.raises(FileNotFoundError):
        PlacementArea.load()


def test_the_same_spot_four_times_is_no_area(tmp_path, capsys):
    follower = LimpFollower([resting_at(0.0)] * len(PLACES))
    asked = []
    record_table(
        follower, tmp_path / "safety.json", follower.wait, confirm=lambda q, default: asked.append(q) or default
    )
    assert len(asked) == 1  # only z_min
    assert "No placement area" in capsys.readouterr().out

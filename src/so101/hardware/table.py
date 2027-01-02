"""Measure the height of the table: rest the limp follower's gripper on it by hand, and read its joints.

The slow touch at the edge of the workspace (`WorkspaceLimit.touch_depth`) is only as gentle as `z_min` is accurate. The
model has the table at z = 0, but the bottom of the base and the calibration are some millimetres off on a real arm.

`so101-setup` runs this after calibrating the follower; `uv run so101-setup --table` runs only this step. The torque is
off, so the arm presses on the table with no more than its own weight and your hand. See docs/safety.md.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from so101.conventions import JOINTS
from so101.kinematics import ArmPoints
from so101.safety import SafetyLimits
from so101.utils.paths import SAFETY_CONFIG_PATH, VIS_CONFIG_PATH, pretty
from so101.utils.prompts import ask_yes_no, header

SUFFIX = ".pos"
# Where to rest the gripper. Spread out: a joint that is a bit off gives another height near the base than far away.
PLACES = ("close by, left", "close by, right", "halfway, straight ahead", "far away, left", "far away, right")
UNEVEN = 0.004  # m between the lowest and the highest spot: more points to a calibration error or a tilted table
FAR = 0.03  # m from z = 0, where the model has the table: further is a mistake, or the base stands on something
DEFAULT_MARGIN = 0.01  # m above the table for z_min when the fingertips may not go past it (touch_depth = 0)


@dataclass(frozen=True)
class Spot:
    """One measurement: where a fingertip touched the table, in metres in the base frame."""

    x: float
    y: float
    height: float


def table_height(spots: Sequence[Spot]) -> float:
    """The height of the highest spot (m), so that the arm presses into the table nowhere."""
    return max(spot.height for spot in spots)


def unevenness(spots: Sequence[Spot]) -> float:
    """The difference (m) between the highest and the lowest spot."""
    return table_height(spots) - min(spot.height for spot in spots)


def recommended_z_min(height: float, limits: SafetyLimits) -> float:
    """`workspace.z_min` for a table at `height`: `touch_depth` above it, as the fingertips may go that far past it."""
    return round(height + (limits.workspace_limit.touch_depth or DEFAULT_MARGIN), 4)


def save_z_min(z_min: float, path: Path = SAFETY_CONFIG_PATH) -> None:
    """Store `z_min` in the safety file `path`; its other settings are kept."""
    limits = SafetyLimits.load(path)  # creates the file when missing
    replace(limits, workspace=replace(limits.workspace, z_min=z_min))  # validates before anything is written
    data = json.loads(path.read_text())
    data.setdefault("workspace", {})["z_min"] = z_min
    path.write_text(json.dumps(data, indent=4) + "\n")


def _measure_spot(follower, arm: ArmPoints, place: str, wait: Callable[[str], str]) -> Spot:
    """Wait until the gripper rests on the table, and read where. Asks again when a fingertip isn't the lowest point."""
    while True:
        wait(f"  {place}: press ENTER when the gripper rests on the table...")
        obs = follower.get_observation()
        points = arm.position_array({joint: float(obs[f"{joint}{SUFFIX}"]) for joint in JOINTS})
        bottoms = points[:, 2] - arm.radii
        lowest = int(bottoms.argmin())
        if arm.fingertips[lowest]:
            spot = Spot(float(points[lowest, 0]), float(points[lowest, 1]), float(bottoms[lowest]))
            print(f"    {spot.height * 1000:.1f} mm  (x {spot.x:.2f} m, y {spot.y:.2f} m)")
            return spot
        print(f"    Not measured: {arm.names[lowest]} is lower than the fingertips. Point the gripper down.")


def record_table(
    follower,
    path: Path = SAFETY_CONFIG_PATH,
    wait: Callable[[str], str] = input,
    confirm: Callable[..., bool] = ask_yes_no,
) -> float | None:
    """Connect `follower` (a `RealFollower`), turn its torque off, let the user rest its gripper on the table at every
    one of `PLACES`, and store the `z_min` that fits in `path`.

    `wait(prompt)` blocks until the user is ready, `confirm(question, default=...)` asks before storing. Returns the
    stored `z_min` (m), None when the user said no. The follower is disconnected at the end, with its torque off.
    """
    limits = SafetyLimits.load(path)
    arm = ArmPoints()
    header("Height of the table")
    print(
        "You rest the gripper on the table by hand at a few spots, with the follower's torque off. The arm then knows\n"
        "how high the table is, and touches it gently."
    )
    follower.connect()
    try:
        wait("\nHold the follower arm: its torque turns off. Press ENTER when you hold it...")
        follower.disable_torque()
        print("\nClose the gripper and point it straight down. Rest its tip on the table, without pushing:")
        spots = [_measure_spot(follower, arm, place, wait) for place in PLACES]
        print("Done: lay the arm down.")
    finally:
        follower.disconnect()

    height, doubtful = table_height(spots), False
    print(f"\nHighest spot: {height * 1000:.1f} mm. Difference between the spots: {unevenness(spots) * 1000:.1f} mm.")
    if unevenness(spots) > UNEVEN:
        doubtful = True
        print(
            "Warning: the spots differ a lot. Did the gripper rest on the table at every spot? Otherwise the calibration\n"
            "is a bit off, or the table is not flat and level."
        )
    if abs(height) > FAR:
        doubtful = True
        print(
            f"Warning: that is more than {FAR * 100:.0f} cm from the bottom of the base. This is only right when the base\n"
            "stands higher or lower than the table."
        )

    z_min = recommended_z_min(height, limits)
    print(f"z_min is now {limits.workspace.z_min}; {z_min} fits this table.")
    if not confirm(f"Store z_min = {z_min} in {pretty(path)}?", default=not doubtful):
        print("Nothing was stored. Measure again with `uv run so101-setup --table`.")
        return None
    save_z_min(z_min, path)
    print("Stored.")
    return z_min


def setup_table(config: dict, path: Path = SAFETY_CONFIG_PATH) -> float | None:
    """`record_table` for the follower in the arm config (`so101.config.load_config()` / `save_config`)."""
    from so101.hardware.devices import make_follower_device
    from so101.viz.config import VisualizationConfig

    vis = VisualizationConfig(VIS_CONFIG_PATH)
    follower, _ = make_follower_device(config, use_camera=False, calibration=vis.joint_calibration)
    return record_table(follower, path)

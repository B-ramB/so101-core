"""Measure the table: rest the limp follower's gripper on it by hand, and read its joints.

You touch the four corners of the area where you want to pick and place, and its middle. That gives two things: the
height of the table, stored as `z_min` in safety.json, and the placement area (`so101.placement`).

The slow touch at the edge of the workspace (`WorkspaceLimit.touch_depth`) is only as gentle as `z_min` is accurate. The
model has the table at z = 0, but the bottom of the base and the calibration are some millimetres off on a real arm.

`so101-setup` runs this after calibrating the follower; `uv run so101-setup --table` runs only this step. The torque is
off, so the arm presses on the table with no more than its own weight and your hand. See docs/safety.md.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from so101.conventions import GRIPPER, JOINTS
from so101.kinematics import ArmPoints
from so101.placement import PlacementArea
from so101.safety import SafetyLimits
from so101.utils.paths import PLACEMENT_AREA_PATH, SAFETY_CONFIG_PATH, VIS_CONFIG_PATH, pretty
from so101.utils.prompts import ask_yes_no, header

SUFFIX = ".pos"
CORNERS = ("near left corner", "near right corner", "far right corner", "far left corner")
PLACES = (*CORNERS, "middle")
UNEVEN = 0.004  # m between the lowest and the highest spot: more points to a calibration error or a tilted table
FAR = 0.03  # m from z = 0, where the model has the table: further is a mistake, or the base stands on something
DEFAULT_MARGIN = 0.01  # m above the table for z_min when the fingertips may not go past it (touch_depth = 0)


@dataclass(frozen=True)
class Spot:
    """One measurement: where a fingertip touched the table, in metres in the base frame. reachable: the arm can take
    that pose by itself, inside its joint limits and workspace."""

    x: float
    y: float
    height: float
    reachable: bool = True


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


def _out_of_reach(q: dict[str, float], arm: ArmPoints, limits: SafetyLimits) -> str | None:
    """Why `SafeFollower` would not take the arm to `q`, a pose set by hand; None when it would.

    The gripper joint doesn't count: closed by hand it goes past its soft limit. Nor does `z_min`, which this measures.
    """
    joints = [j for j in JOINTS if j != GRIPPER and not limits.joint_limits[j][0] <= q[j] <= limits.joint_limits[j][1]]
    if joints:
        return f"{', '.join(joints)} outside joint_limits"
    if replace(limits.workspace, z_min=None).arm_excess(arm.positions(q), arm.points) > 0:
        return "outside the workspace"
    return None


def _measure_spot(follower, arm: ArmPoints, limits: SafetyLimits, place: str, wait: Callable[[str], str]) -> Spot:
    """Wait until the gripper rests on the table, and read where. Asks again when a fingertip isn't the lowest point."""
    while True:
        wait(f"  {place}: press ENTER when the gripper rests on the table...")
        obs = follower.get_observation()
        q = {joint: float(obs[f"{joint}{SUFFIX}"]) for joint in JOINTS}
        points = arm.position_array(q)
        bottoms = points[:, 2] - arm.radii
        lowest = int(bottoms.argmin())
        if arm.fingertips[lowest]:
            problem = _out_of_reach(q, arm, limits)
            spot = Spot(*points[lowest, :2].tolist(), float(bottoms[lowest]), reachable=problem is None)
            print(f"    {spot.height * 1000:.1f} mm  (x {spot.x:.2f} m, y {spot.y:.2f} m)")
            if problem:
                print(f"    Warning: the arm can't take this pose by itself: {problem}.")
            return spot
        print(f"    Not measured: {arm.names[lowest]} is lower than the fingertips. Point the gripper down.")


def _store_z_min(spots: Sequence[Spot], limits: SafetyLimits, path: Path, confirm: Callable[..., bool]) -> float | None:
    """Show the height of the table, and store the `z_min` that fits after confirmation."""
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
        print("z_min was not stored. Measure again with `uv run so101-setup --table`.")
        return None
    save_z_min(z_min, path)
    print("Stored.")
    return z_min


def _store_area(corners: Sequence[Spot], path: Path, confirm: Callable[..., bool]) -> None:
    """Store the placement area with these corners after confirmation."""
    try:
        area = PlacementArea(tuple((spot.x, spot.y, spot.height) for spot in corners))
    except ValueError as e:
        print(f"\nNo placement area: {e}.")
        return
    reachable = all(spot.reachable for spot in corners)
    if not reachable:
        print("\nWarning: the arm can't reach every corner of the placement area by itself, see above.")
    if confirm(f"\nStore the four corners as the placement area in {pretty(path)}?", default=reachable):
        area.save(path)
        print("Stored.")
    else:
        print("The placement area was not stored.")


def record_table(
    follower,
    path: Path = SAFETY_CONFIG_PATH,
    wait: Callable[[str], str] = input,
    confirm: Callable[..., bool] = ask_yes_no,
    area_path: Path = PLACEMENT_AREA_PATH,
) -> float | None:
    """Connect `follower` (a `RealFollower`), turn its torque off, and let the user rest its gripper on the table at
    every one of `PLACES`. Store the `z_min` that fits in `path`, and the corners as the placement area in `area_path`.

    `wait(prompt)` blocks until the user is ready, `confirm(question, default=...)` asks before storing each of the two.
    Returns the stored `z_min` (m), None when the user said no. The follower is disconnected at the end, with its torque
    off.
    """
    limits = SafetyLimits.load(path)
    arm = ArmPoints()
    header("The table and the placement area")
    print(
        "You rest the gripper on the table by hand, with the follower's torque off: at the four corners of the area\n"
        "where you want to pick and place, and in its middle. Left and right are as seen from the arm."
    )
    follower.connect()
    try:
        wait("\nHold the follower arm: its torque turns off. Press ENTER when you hold it...")
        follower.disable_torque()
        print("\nClose the gripper and point it straight down. Rest its tip on the table, without pushing:")
        spots = [_measure_spot(follower, arm, limits, place, wait) for place in PLACES]
        print("Done: lay the arm down.")
    finally:
        follower.disconnect()

    z_min = _store_z_min(spots, limits, path, confirm)
    _store_area(spots[: len(CORNERS)], area_path, confirm)
    return z_min


def setup_table(config: dict, path: Path = SAFETY_CONFIG_PATH) -> float | None:
    """`record_table` for the follower in the arm config (`so101.config.load_config()` / `save_config`)."""
    from so101.hardware.devices import make_follower_device
    from so101.viz.config import VisualizationConfig

    vis = VisualizationConfig(VIS_CONFIG_PATH)
    follower, _ = make_follower_device(config, use_camera=False, calibration=vis.joint_calibration)
    return record_table(follower, path)

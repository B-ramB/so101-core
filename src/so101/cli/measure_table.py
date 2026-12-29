"""Measure the height of the table by tapping it with the follower, and store it as z_min in so101_config/safety.json.

The closed gripper goes down at 1 cm/s on 3 x 3 spots in front of the arm, until it stays behind its target. The highest
spot counts. After your confirmation, `workspace.z_min` becomes that height plus `touch_depth`, so that the fingertips
may just reach the table (see docs/safety.md). Do this after the calibration, and again when the arm or table moved.

Only the follower has to be connected. With --sim the follower is the MuJoCo simulation, to see what will happen.

Run with:
    uv run --extra sim so101-measure-table --sim
    uv run so101-measure-table
"""

import argparse
import logging
import sys

from so101.robot import Follower
from so101.safety import SafetyLimits
from so101.table import (
    DEEPEST,
    UNEVEN,
    Spot,
    TableNotFoundError,
    measure_table,
    recommended_z_min,
    save_z_min,
    table_height,
    unevenness,
)
from so101.utils.paths import SAFETY_CONFIG_PATH, VIS_CONFIG_PATH, pretty
from so101.utils.prompts import ask_yes_no, header

HZ = 30


def make_robot(sim: bool) -> Follower:
    if sim:
        try:
            from so101.sim.follower import MujocoFollower
        except ImportError:
            sys.exit("MuJoCo is not installed. Run with the sim extra: `uv run --extra sim so101-measure-table --sim`.")
        return MujocoFollower(control_hz=HZ, viewer=True, scene="scene_table.xml")

    from so101.config import load_config
    from so101.hardware.devices import make_follower_device
    from so101.viz.config import VisualizationConfig

    vis = VisualizationConfig(VIS_CONFIG_PATH)  # the joint mapping between the arm's degrees and radians
    robot, _ = make_follower_device(load_config(roles=("follower",)), use_camera=False, calibration=vis.joint_calibration)
    return robot


def show(spot: Spot) -> None:
    found = "nothing found" if spot.height is None else f"{spot.height * 1000:6.1f} mm"
    print(f"  x {spot.x:5.2f} m, y {spot.y:5.2f} m: {found}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sim", action="store_true", help="tap the table of the MuJoCo sim instead of the real one")
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)  # every command is limited on purpose; no warnings about that

    limits = SafetyLimits.load()
    header("Height of the table")
    print(
        "The follower taps the table at up to 9 spots, within 35 cm of its base. This takes 1 to 2 minutes.\n"
        f"It moves down at 1 cm/s, presses with up to about 35 N (in the sim), and stops at the latest\n"
        f"{DEEPEST * 100:.0f} cm below where the table should be.\n\n"
        "  - Clear the table: remove everything within reach of the arm.\n"
        "  - Lay something soft and flat down the first time, e.g. a thin cloth.\n"
        "  - Keep a hand near the power switch. Ctrl+C stops, and moves the arm to its rest pose."
    )
    if not ask_yes_no("\nIs the table clear?", default=False):
        sys.exit("Nothing was moved.")

    robot = make_robot(args.sim)
    print("\nHeight of the table, in the arm's base frame:")
    try:
        spots = measure_table(robot, limits, hz=HZ, report=show)
    except TableNotFoundError as e:
        sys.exit(f"\n{e} Nothing was stored.")
    except KeyboardInterrupt:
        sys.exit("\nStopped. Nothing was stored.")

    height = table_height(spots)
    print(f"\nHighest spot: {height * 1000:.1f} mm. Difference between the spots: {unevenness(spots) * 1000:.1f} mm.")
    if unevenness(spots) > UNEVEN:
        print("Warning: the spots differ a lot. Check the calibration, and whether the table is flat and level.")
    if any(spot.height is None for spot in spots):
        print("Warning: some spots had no table. Is the edge of the table there?")

    z_min = recommended_z_min(height, limits)
    print(f"\nz_min is now {limits.workspace.z_min}; {z_min} fits this table (its height plus touch_depth).")
    if args.sim:
        print("This is the table of the sim: the real one can be higher or lower.")
    if ask_yes_no(f"Store z_min = {z_min} in {pretty(SAFETY_CONFIG_PATH)}?", default=False):
        save_z_min(z_min)
        print("Stored.")
    else:
        print("Nothing was stored.")


if __name__ == "__main__":
    main()

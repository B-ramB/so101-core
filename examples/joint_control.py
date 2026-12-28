"""Move the follower's wrist_flex in a sine wave and print what the safety layer clipped.

The arm comes from `so101.make_follower`: the MuJoCo sim by default, the real arm with --real. Both are wrapped in
`SafeFollower`: every command is clamped to the soft limits in so101_config/safety.json, moves at most `max_step` per
command, and is held when it would leave the workspace. When the script ends (or on Ctrl+C) the arm first moves to its
rest pose. Joint values are model radians.

The sine wave starts at the current pose. The default amplitude stays inside the soft limits; with `--amplitude 2`
wrist_flex runs into its soft limit (about ±1.55 rad) and its step limit, and you see the safety layer clip it.

Run with, in this repository:
    uv run --extra sim python examples/joint_control.py                  # sim, no viewer, 5 s
    uv run --extra sim python examples/joint_control.py --amplitude 2    # watch the safety layer clip
    uv run --extra sim mjpython examples/joint_control.py --viewer       # in the MuJoCo viewer (python on Linux)
    uv run --extra sim python examples/joint_control.py --amplitude 2 --rerun   # requested, sent, measured in Rerun
    uv run python examples/joint_control.py --real                       # the real arm (after `uv run so101-setup`)

In your own project, copy this file and drop the `--extra sim` (see docs/use-in-your-project.md). The sim needs the
URDFs: `uv run so101-fetch-urdfs`.
"""

import argparse
import logging
import math
import time
from pathlib import Path

from so101 import make_follower

JOINT = "wrist_flex.pos"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--real", action="store_true", help="run on the real arm instead of the sim")
    parser.add_argument("--seconds", type=float, default=5.0, help="how long to move (default %(default)s)")
    parser.add_argument("--amplitude", type=float, default=0.5, help="sine amplitude in rad (default %(default)s)")
    parser.add_argument("--period", type=float, default=2.0, help="sine period in s (default %(default)s)")
    parser.add_argument("--hz", type=int, default=30, help="control loop frequency (default %(default)s)")
    parser.add_argument("--viewer", action="store_true", help="show the sim in the MuJoCo viewer (macOS: mjpython)")
    parser.add_argument("--rerun", action="store_true", help="plot requested, sent and measured per joint in Rerun")
    parser.add_argument("--save", type=Path, help="write that Rerun recording to this .rrd file")
    args = parser.parse_args(argv)
    if args.real and args.viewer:
        parser.error("--viewer is only for the sim")
    # SafeFollower logs a warning (at most once per second) whenever it limits a command.
    logging.basicConfig(level=logging.WARNING, format="  %(message)s")

    visualizer = None
    if args.rerun or args.save:
        from so101.utils.paths import FOLLOWER_URDF
        from so101.viz.rerun_arm import Visualizer

        # Per joint: what this script asked for, what SafeFollower sent on, and what the arm measured.
        visualizer = Visualizer(
            show_urdf=FOLLOWER_URDF.exists(),
            leader_model=False,
            command_label="requested",
            app_id="so101_joint_control",
            spawn=args.rerun,
            save=args.save,
        )

    # joint_state: the sim also reports joint velocities and efforts, for the plots.
    arm = make_follower(
        "real" if args.real else "sim",
        viewer=args.viewer,
        control_hz=args.hz,
        joint_state=visualizer is not None and not args.real,
    )
    try:
        run(arm, args, visualizer)
    finally:
        if visualizer is not None:
            visualizer.close()
        if args.save:
            print(f"Saved {args.save}. Open it with: uv run rerun {args.save}")


def run(arm, args: argparse.Namespace, visualizer=None) -> None:
    with arm:
        pose = arm.get_observation()
        positions = {key.removesuffix(".pos"): value for key, value in pose.items() if key.endswith(".pos")}
        print("Current pose (rad):", ", ".join(f"{joint} {value:.3f}" for joint, value in positions.items()))
        centre = pose[JOINT]

        steps = round(args.seconds * args.hz)
        limited, held = 0, 0
        worst: dict[str, tuple[float, float]] = {}  # key -> (requested, sent) with the largest difference
        print(f"Moving {JOINT} around {centre:.3f} rad by ±{args.amplitude} rad for {args.seconds} s...")
        for step in range(steps):
            start = time.perf_counter()
            target = centre + args.amplitude * math.sin(2 * math.pi * step / (args.period * args.hz))
            forwarded = arm.send_action({JOINT: target})
            if visualizer is not None:
                visualizer.log_step(arm.get_observation(), {JOINT: target}, forwarded)
            if arm.last_clipped:
                limited += 1
                for key, (requested, sent) in arm.last_clipped.items():
                    if key not in worst or abs(requested - sent) > abs(worst[key][0] - worst[key][1]):
                        worst[key] = (requested, sent)
            held += arm.last_held
            time.sleep(max(1 / args.hz - (time.perf_counter() - start), 0.0))

        print(f"\nThe safety layer limited {limited} of {steps} commands", end="")
        print(f", {held} of them changed at the edge of the workspace." if held else ".")
        for key, (requested, sent) in worst.items():
            print(f"  {key}: largest cut {requested:.3f} -> {sent:.3f} rad")
        print(f"{JOINT} is now at {arm.get_observation()[JOINT]:.3f} rad. Moving to the rest pose, then disconnecting.")


if __name__ == "__main__":
    main()

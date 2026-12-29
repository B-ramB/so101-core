"""Teleoperate the SO-101 follower with the leader arm, visualized in Rerun.

Uses the setup produced by `uv run so101-setup` (so101_config/arm_config.json):
  - leader / follower ports and calibration files
  - the wrist camera

With --sim the follower is the MuJoCo simulation (`MujocoFollower`, needs the `sim` extra) instead of the real arm:
only the leader has to be connected. The MuJoCo viewer shows the sim arm.

Joint values pass through the loop in model radians, the so101 standard: the leader's degrees are converted with
the joint mapping in so101_config/visualization.json, and back to degrees for the real follower.

The follower (real and sim) is wrapped in `SafeFollower`: every target is clamped to the soft limits in
so101_config/safety.json, and moves at most `max_step` per frame. When teleop stops (Ctrl+C or an error), the
follower first moves to the `rest_pose` in safety.json, then its torque goes off. See docs/safety.md.

Rerun shows:
  - the follower and leader URDF models moving with the arms (the follower model shows the sim state with --sim; the
    URDFs in use, see so101_config/description.json; fetch the stock ones with `uv run so101-fetch-urdfs`)
  - the workspace from safety.json: its edge, where the arm slows down, where only the fingertips may come, and the
    checked points of the arm, coloured by what the workspace does to them
  - the wrist camera as a frustum attached to the follower gripper, with the live image projected in it
  - the joint positions in radians (leader action vs. follower observation) as time series

How the models and the camera are drawn is configured in so101_config/visualization.json (copied
from the package defaults on first run). The file is reloaded while running: edit, save, and Rerun updates.

Visualization uses Rerun (https://rerun.io): a viewer window is spawned automatically. Use --no-rerun to
teleoperate without it.

Run with:
    uv run so101-teleop            # default 30 Hz
    uv run so101-teleop --hz 60 --no-camera
    uv run so101-teleop --no-rerun
    uv run --extra sim so101-teleop --sim
"""

import argparse
import sys
import time
import warnings

from so101.config import load_config
from so101.description import RobotDescription
from so101.hardware.devices import make_follower_device, make_leader_device
from so101.robot import Follower, Leader
from so101.safety import SafeFollower
from so101.utils.paths import SAFETY_CONFIG_PATH, VIS_CONFIG_PATH, pretty
from so101.viz.config import VisualizationConfig


def run_teleop_loop(
    robot: Follower, teleop: Leader, control_hz: int, visualizer=None, max_steps: int | None = None
) -> int:
    """Connect both, let the follower copy the leader at `control_hz` until Ctrl+C or `max_steps`, then disconnect both.

    Ctrl+C and errors (e.g. an `UnsafeActionError`) end the loop the same way: a `SafeFollower` moves to its rest pose
    before its torque goes off (`SafeFollower.disconnect`), and the error is raised after that.

    `robot` is any `Follower` (`RealFollower` or `MujocoFollower`) and `teleop` any `Leader` (`RealLeader`); actions
    and observations are joint positions in model radians. `visualizer.log_step(obs, action, sent)` is called after every
    step, with `sent` what the follower actually sent (after `SafeFollower`). Returns the number of steps run.
    """
    steps = 0
    try:
        robot.connect()
        teleop.connect()
        print(f"Teleoperating at {control_hz} Hz. Press Ctrl+C to stop.")
        while max_steps is None or steps < max_steps:
            loop_start = time.perf_counter()
            action = teleop.get_action()
            sent = robot.send_action(action)
            obs = robot.get_observation()
            if visualizer:
                visualizer.log_step(obs, action, sent)
            steps += 1

            dt = time.perf_counter() - loop_start
            time.sleep(max(1 / control_hz - dt, 0.0))
            print(f"\rLoop: {(time.perf_counter() - loop_start) * 1e3:5.1f} ms", end="", flush=True)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        disconnect(teleop, robot)
    return steps


def disconnect(teleop: Leader, robot: Follower) -> None:
    """Disconnect the leader, then the follower; a `SafeFollower` first moves to its rest pose (Ctrl+C skips that)."""
    try:
        if teleop.is_connected:
            teleop.disconnect()
    finally:
        if robot.is_connected:
            if isinstance(robot, SafeFollower):
                print("\nMoving the follower to its rest pose before turning torque off (Ctrl+C to skip)...")
            try:
                robot.disconnect()
            except KeyboardInterrupt:
                print("Skipped the rest pose; torque is off.")


def make_sim_follower(control_hz: int, use_camera: bool, scene: str) -> tuple[Follower, tuple[int, int] | None]:
    try:
        from so101.sim.follower import MujocoFollower
    except ImportError:
        sys.exit("MuJoCo is not installed. Run with the sim extra: `uv run --extra sim so101-teleop --sim`.")
    # joint_state: the joint velocities and efforts, for the Rerun plots (the real follower doesn't report them).
    robot = MujocoFollower(control_hz=control_hz, camera=use_camera, viewer=True, scene=scene, joint_state=True)
    return robot, robot.camera_size if use_camera else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hz", type=int, default=30, help="control loop frequency in Hz (default 30)")
    parser.add_argument("--sim", action="store_true", help="drive the MuJoCo sim instead of the real follower")
    parser.add_argument("--scene", default="scene_box.xml", help="sim scene in so101_config/mujoco (with --sim)")
    parser.add_argument("--no-camera", action="store_true", help="run without the wrist camera")
    parser.add_argument("--no-urdf", action="store_true", help="don't show the URDF models in Rerun")
    parser.add_argument("--no-rerun", action="store_true", help="teleoperate without the Rerun visualization")
    args = parser.parse_args()

    config = load_config(roles=("leader",) if args.sim else ("leader", "follower"))
    vis = VisualizationConfig(VIS_CONFIG_PATH)  # the joint mapping between the leader's degrees and radians
    # The camera image is only used for the visualization.
    use_camera = not (args.no_camera or args.no_rerun)
    teleop = make_leader_device(config, vis.joint_calibration)
    if args.sim:
        robot, camera_size = make_sim_follower(args.hz, use_camera, args.scene)
    else:
        robot, camera_size = make_follower_device(config, use_camera, vis.joint_calibration)
    robot = SafeFollower(robot, brake=True, control_hz=args.hz)
    print(f"Safety limits from {pretty(SAFETY_CONFIG_PATH)} (soft joint limits, max step per frame).")

    visualizer = None
    if not args.no_rerun:
        from so101.viz.rerun_arm import Visualizer

        description = RobotDescription.load()
        show_urdf = not args.no_urdf and description.follower_urdf.exists()
        if not args.no_urdf and not show_urdf:
            print(
                f"No URDF found at {pretty(description.follower_urdf)} ({description.missing_hint()}) "
                "Showing data only."
            )
        # Joint values outside the URDF limits are clamped; don't spam a warning every frame.
        warnings.filterwarnings("ignore", message=".*limit.*", category=UserWarning)
        visualizer = Visualizer(vis, show_urdf, camera_size, description=description, safety=robot)
        print(f"Edit {pretty(VIS_CONFIG_PATH)} while running to adjust the camera pose and joint offsets.")
    else:
        print("Rerun visualization is off (--no-rerun).")

    print("Connecting to the leader arm and the sim..." if args.sim else "Connecting to the arms...")
    try:
        run_teleop_loop(robot, teleop, args.hz, visualizer)
    finally:
        if visualizer is not None:
            visualizer.close()


if __name__ == "__main__":
    main()

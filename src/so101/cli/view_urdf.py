"""Show the follower and leader URDF models in use (so101_config/description.json) in Rerun at the calibration mid stance, without any arm connected.

lerobot calibrates every joint around the middle of its range of motion: in the mid stance every body joint reads
0 degrees and the gripper reads 50 %. This command draws both models in exactly that stance, passed through the joint
mapping in so101_config/visualization.json. Put the real arm in its mid stance (the pose you held during calibration)
and edit `joints.<joint>.offset` / `invert` until the model matches it. The file is reloaded while this runs.

It also draws the workspace from so101_config/safety.json, with its braking and touch zones. Edit `workspace` and
`workspace_limit` there and see them change, without an arm. (so101-teleop reads the limits only when it starts.)

Run with:
    uv run so101-view-urdf          # stop with Ctrl+C
"""

import argparse
import sys
import time
import warnings

import rerun as rr

from so101.conventions import JOINTS, JointPositions
from so101.description import RobotDescription
from so101.utils.paths import SAFETY_CONFIG_PATH, VIS_CONFIG_PATH, pretty
from so101.viz.config import VisualizationConfig
from so101.viz.rerun_arm import ArmModel
from so101.viz.workspace import LiveLimits, WorkspaceView

# Real-arm readings in the calibration mid stance: body joints in degrees, gripper in percent.
MID_STANCE = {joint: 50.0 if joint == "gripper" else 0.0 for joint in JOINTS}


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    description = RobotDescription.load()
    if not description.follower_urdf.exists():
        sys.exit(f"No URDF found at {pretty(description.follower_urdf)}. {description.missing_hint()}")
    warnings.filterwarnings("ignore", message=".*limit.*", category=UserWarning)

    vis = VisualizationConfig(VIS_CONFIG_PATH)
    try:
        live = LiveLimits()
    except ValueError as e:
        sys.exit(str(e))
    rr.init("so101_urdf_view", spawn=True)
    workspace = WorkspaceView(live.limits)

    follower = ArmModel("follower", description.follower_urdf)
    leader_urdf = description.leader_urdf
    leader = ArmModel("leader", leader_urdf) if leader_urdf is not None and leader_urdf.exists() else None

    def draw() -> None:
        mid_stance = JointPositions.from_degrees(MID_STANCE, vis.joint_calibration()).radians
        if leader:
            leader.log_placement(vis.data["leader_model_offset_m"])
        for model in (follower, leader):
            if model:
                model.log_positions(mid_stance)
        workspace.log(mid_stance)

    draw()
    print(f"Showing the mid stance (body joints 0 deg, gripper 50 %). Edit {pretty(VIS_CONFIG_PATH)} to align the")
    print("model with the real arm; changes show up within half a second.")
    print(f"The workspace comes from {pretty(SAFETY_CONFIG_PATH)}; edit it and it changes too. Press Ctrl+C to stop.")
    try:
        while True:
            if vis.reload_if_changed():
                draw()
            if live.reload_if_changed():
                workspace.draw(live.limits)
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()

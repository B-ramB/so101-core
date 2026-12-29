"""The SO-101 in Rerun: the URDF models, the wrist camera, and per joint what goes into the arm and what comes out."""

import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import rerun as rr
import rerun.blueprint as rrb

from so101.conventions import (
    CAMERA_NAME,
    EFFORT_SUFFIX,
    GRIPPER,
    GRIPPER_LOWER,
    GRIPPER_UPPER,
    JOINTS,
    VELOCITY_SUFFIX,
    rescale_gripper,
)
from so101.description import RobotDescription
from so101.viz.config import VisualizationConfig, wrist_camera_rotation

if TYPE_CHECKING:
    from so101.safety import SafeFollower

POSITION_SUFFIX = ".pos"
TIME = "time"  # the timeline of `Visualizer`, in seconds
WINDOW_S = 10.0  # the joint plots show the last WINDOW_S seconds up to the time cursor
FLUSH_TIMEOUT_S = 5.0
# Series in the joint plots -> color (the dark steps of the dataviz palette: the Rerun viewer is dark).
SERIES_COLORS = {"command": "#3987e5", "sent": "#d95926", "measured": "#199e70", "reported": "#9085e9"}


def _rgb(color: str) -> tuple[int, int, int]:
    return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)


class ArmModel:
    """A URDF model in Rerun whose joints follow joint positions in model radians.

    recording: where to log; None logs to the global recording (`rr.init`).
    """

    def __init__(self, name: str, urdf_path: Path, recording: rr.RecordingStream | None = None):
        self.name = name
        self.recording = recording
        self.tree = rr.urdf.UrdfTree.from_file_path(
            urdf_path,
            entity_path_prefix=name,
            frame_prefix=f"{name}/",
            static_transform_entity_path=f"{name}/tf_static",
        )
        self.tree.log_urdf_to_recording(recording)
        self.root_frame = f"{name}/{self.tree.root_link().name}"
        self.joints = {j.name: j for j in self.tree.joints() if j.joint_type in ("revolute", "continuous")}
        gripper = self.joints[GRIPPER]  # the leader's gripper range differs from the follower's
        self.gripper_limits = (gripper.limit_lower, gripper.limit_upper)
        self.log_placement([0.0, 0.0, 0.0])

    def log_placement(self, offset: list[float]) -> None:
        """Attach the URDF root to the scene root so both arms share one 3D space."""
        rr.log(
            f"{self.name}/root",
            rr.Transform3D(translation=offset, parent_frame="tf#/", child_frame=self.root_frame),
            static=True,
            recording=self.recording,
        )

    def log_positions(self, radians: dict[str, float]) -> None:
        """Pose the model from joint positions in model radians (the so101 standard, follower gripper range).

        The gripper is rescaled to this model's own gripper range, so the leader URDF (0 ... 0.785 rad) shows the
        same opening as the follower.
        """
        for joint, value in radians.items():
            if joint == GRIPPER:
                value = rescale_gripper(value, (GRIPPER_LOWER, GRIPPER_UPPER), self.gripper_limits)
            if joint in self.joints:
                transform = self.joints[joint].compute_transform(value)
                rr.log(f"{self.name}/joint_transforms/{joint}", transform, recording=self.recording)


def log_wrist_camera(cam: dict, width: int, height: int, recording: rr.RecordingStream | None = None) -> None:
    """Log the camera pose + pinhole on the follower. Static, so a re-log replaces the previous pose."""
    parent = f"follower/{cam['parent_link']}"
    frame = "follower/wrist_camera"
    focal = (height / 2) / math.tan(math.radians(cam["fov_y_deg"]) / 2)
    rr.log(
        "follower/wrist_camera",
        rr.Transform3D(
            translation=cam["xyz_m"],
            quaternion=wrist_camera_rotation(cam).as_quat().tolist(),
            parent_frame=parent,
            child_frame=frame,
        ),
        rr.Pinhole(
            focal_length=focal,
            width=width,
            height=height,
            parent_frame=parent,
            child_frame=frame,
            image_plane_distance=cam["image_plane_distance_m"],
        ),
        static=True,
        recording=recording,
    )
    rr.log("follower/wrist_camera/image", rr.CoordinateFrame(frame), static=True, recording=recording)


def _joints(values: Mapping | None, suffix: str) -> dict[str, float]:
    """{joint: value} for the `"<joint><suffix>"` keys of `values` (an observation or an action)."""
    if not values:
        return {}
    return {joint: float(values[f"{joint}{suffix}"]) for joint in JOINTS if f"{joint}{suffix}" in values}


class Visualizer:
    """The follower in Rerun: per joint what goes in and what comes out, the 3D models, and the wrist camera.

    Per joint, against the `time` timeline (seconds):

        joints/<joint>/position/command    what the control loop asked for (`action`: the leader arm in teleop), rad
        joints/<joint>/position/sent       what reached the robot (`sent`: `send_action`'s return, after SafeFollower)
        joints/<joint>/position/measured   what the robot reports (`obs`)
        joints/<joint>/velocity/<same 3>   the same three, differentiated over time, rad/s
        joints/<joint>/velocity/reported   the robot's own velocity reading, when `obs` has "<joint>.vel"
        joints/<joint>/effort/reported     its effort, N·m, when `obs` has "<joint>.effort" (its own tab, from then on)

    Command vs sent shows where SafeFollower changed a command; sent vs measured how the arm follows (lag, overshoot,
    a joint that stalls at its effort limit).

    vis: the joint mapping and wrist camera pose (so101_config/visualization.json); None loads it.
    show_urdf: draw the follower model, and with `leader_model` the leader model too when its URDF exists.
    description: the URDFs to draw; None loads the ones in use (so101_config/description.json).
    camera_size: (width, height) of the wrist camera image; None without a camera.
    command_label: the name of the command series in the plots: "leader" in teleop, e.g. "policy" for a policy.
    app_id: the Rerun application id. spawn: open the Rerun viewer. save: also write the recording to this .rrd file.
    extra_views: more Rerun views or containers, shown as tabs next to the joint plots. A control loop logs what only
        it knows to `self.recording` right after `log_step` (which set the time), so it shares the recording, the time
        and the layout: one visualizer, extended, not a second one.

    safety: the `SafeFollower` that the loop sends its actions to: also draw its workspace in the 3D view, with the
        braking and touch zones when it brakes, and the checked points coloured by what the workspace does to them
        (`so101.viz.workspace.WorkspaceView`). None draws no workspace.

    Call `close()` at the end, so the .rrd file is complete.
    """

    def __init__(
        self,
        vis: VisualizationConfig | None = None,
        show_urdf: bool = True,
        camera_size: tuple[int, int] | None = None,
        *,
        leader_model: bool = True,
        command_label: str = "leader",
        app_id: str = "so101_teleoperation",
        spawn: bool = True,
        save: Path | None = None,
        extra_views: Sequence[rrb.Container | rrb.View] = (),
        description: RobotDescription | None = None,
        safety: "SafeFollower | None" = None,
    ):
        if not spawn and save is None:
            raise ValueError("Visualizer: nowhere to send the recording; pass spawn=True, save=<file.rrd>, or both")
        self.vis = vis if vis is not None else VisualizationConfig()
        self.show_urdf = show_urdf
        self.camera_size = camera_size
        self.extra_views = tuple(extra_views)
        self.safety = safety
        self.recording = rr.RecordingStream(app_id)
        self._start: float | None = None  # wall clock of the first step, when the caller gives no time
        self._offset = 0.0  # added to the caller's time, so the timeline never goes back (e.g. after a sim reset)
        self._last_time = -math.inf
        self._previous: dict[str, tuple[float, float]] = {}  # "<series>/<joint>" -> (time, rad), for the velocities
        self._effort = False  # whether the robot reported efforts yet: then the Effort tab is shown

        if spawn:
            self.recording.spawn(connect=False)
        sinks: list = [rr.GrpcSink()] if spawn else []
        if save is not None:
            sinks.append(rr.FileSink(str(save)))
        self.recording.set_sinks(*sinks, default_blueprint=self.blueprint())
        self.recording.send_blueprint(self.blueprint())

        self.workspace_view = None
        if safety is not None:
            from so101.viz.workspace import WorkspaceView

            self.workspace_view = WorkspaceView(safety.limits, zones=safety.brakes, recording=self.recording)
        self.follower_model = self.leader_model = None
        if show_urdf:
            description = description if description is not None else RobotDescription.load()
            self.follower_model = ArmModel("follower", description.follower_urdf, self.recording)
            leader = description.leader_urdf
            if leader_model and leader is not None and leader.exists():
                self.leader_model = ArmModel("leader", leader, self.recording)
        labels = {"command": command_label, "sent": "sent", "measured": "measured", "reported": "reported"}
        for joint in JOINTS:
            series = [f"{quantity}/{name}" for quantity in ("position", "velocity") for name in ("command", "sent")]
            series += ["position/measured", "velocity/measured", "velocity/reported", "effort/reported"]
            for path in series:
                name = path.split("/")[1]
                style = rr.SeriesLines(names=labels[name], colors=[_rgb(SERIES_COLORS[name])], widths=[1.5])
                self.recording.log(f"joints/{joint}/{path}", style, static=True)
        self.apply_config()

    def blueprint(self) -> rrb.Blueprint:
        """The layout: the 3D arms | the wrist camera above tabs of joint plots (Position, Velocity, Effort) and the
        `extra_views`."""
        window = rrb.VisibleTimeRange(
            TIME,
            start=rrb.TimeRangeBoundary.cursor_relative(seconds=-WINDOW_S),
            end=rrb.TimeRangeBoundary.cursor_relative(seconds=0.0),
        )

        def joint_plots(quantity: str, unit: str) -> rrb.Grid:
            views = [
                rrb.TimeSeriesView(origin=f"/joints/{joint}/{quantity}", name=f"{joint} ({unit})", time_ranges=window)
                for joint in JOINTS
            ]
            return rrb.Grid(*views, grid_columns=2, name=quantity.capitalize())

        tabs = [joint_plots("position", "rad"), joint_plots("velocity", "rad/s")]
        if self._effort:
            tabs.append(joint_plots("effort", "N·m"))
        side: list = []
        if self.camera_size:
            side.append(rrb.Spatial2DView(origin="/follower/wrist_camera/image", name="Wrist camera"))
        side.append(rrb.Tabs(*tabs, *self.extra_views))
        views: list = []
        if self.show_urdf or self.safety is not None:
            views.append(rrb.Spatial3DView(origin="/", name="Arms"))
        views.append(rrb.Vertical(*side))
        return rrb.Blueprint(rrb.Horizontal(*views, column_shares=[2, 1][: len(views)]))

    def apply_config(self) -> None:
        """(Re)log everything that depends on so101_config/visualization.json."""
        if self.leader_model:
            self.leader_model.log_placement(self.vis.data["leader_model_offset_m"])
        if self.follower_model and self.camera_size:
            log_wrist_camera(self.vis.camera, *self.camera_size, recording=self.recording)

    def log_step(self, obs: Mapping, action: Mapping, sent: Mapping | None = None, t: float | None = None) -> None:
        """Log one control step at time `t`. Joint values in model radians, keyed `"<joint>.pos"` as in lerobot.

        obs: the follower's observation: positions, plus velocities, efforts and the camera image when it has them.
        action: the command the loop sent (to SafeFollower). sent: what reached the robot, `send_action`'s return.
            Either may be partial (only some joints).
        t: seconds on the robot's clock; default the wall-clock time since the first step. Pass it when the robot's
            clock is not the wall clock, e.g. a sim running faster than real time (`step / control_hz`). When `t` goes
            back (a sim reset), the timeline goes on from where it was and the velocities start afresh.
        """
        now = self._time(t)
        self.recording.set_time(TIME, duration=now)
        if self.vis.reload_if_changed():
            self.apply_config()

        positions = {
            "command": _joints(action, POSITION_SUFFIX),
            "sent": _joints(sent, POSITION_SUFFIX),
            "measured": _joints(obs, POSITION_SUFFIX),
        }
        for name, values in positions.items():
            for joint, value in values.items():
                self.recording.log(f"joints/{joint}/position/{name}", rr.Scalars(value))
                velocity = self._velocity(f"{name}/{joint}", now, value)
                if velocity is not None:
                    self.recording.log(f"joints/{joint}/velocity/{name}", rr.Scalars(velocity))
        for joint, value in _joints(obs, VELOCITY_SUFFIX).items():
            self.recording.log(f"joints/{joint}/velocity/reported", rr.Scalars(value))
        efforts = _joints(obs, EFFORT_SUFFIX)
        if efforts and not self._effort:
            self._effort = True
            self.recording.send_blueprint(self.blueprint())
        for joint, value in efforts.items():
            self.recording.log(f"joints/{joint}/effort/reported", rr.Scalars(value))

        if self.follower_model:
            self.follower_model.log_positions(positions["measured"])
        if self.leader_model:
            self.leader_model.log_positions(positions["command"])
        if self.workspace_view and len(positions["measured"]) == len(JOINTS):
            status = self.safety.workspace_status()
            self.workspace_view.log(positions["measured"], status.points, status.slowed)
        if CAMERA_NAME in obs:
            image = rr.Image(obs[CAMERA_NAME]).compress(jpeg_quality=80)
            self.recording.log("follower/wrist_camera/image", image)

    def close(self) -> None:
        """Send what is still buffered and finish the .rrd file. A closed viewer is only reported."""
        try:
            self.recording.flush(timeout_sec=FLUSH_TIMEOUT_S)
        except RuntimeError as e:
            print(f"Rerun viewer not reached ({e}); the .rrd file, if any, is complete.")
        self.recording.disconnect()

    def _time(self, t: float | None) -> float:
        if t is None:
            now = time.perf_counter()
            if self._start is None:
                self._start = now
            t = now - self._start
        t += self._offset
        if t < self._last_time:  # the robot's clock went back (a sim reset): go on from here, velocities afresh
            self._offset += self._last_time - t
            t = self._last_time
            self._previous.clear()
        self._last_time = t
        return t

    def _velocity(self, key: str, t: float, value: float) -> float | None:
        """(value - previous value) / (t - previous t) for this series and joint; None for its first sample."""
        previous = self._previous.get(key)
        self._previous[key] = (t, value)
        if previous is None or t <= previous[0]:
            return None
        return (value - previous[1]) / (t - previous[0])

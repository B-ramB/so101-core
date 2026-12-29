"""The interfaces every so101 follower and leader has, real or simulated. Joint values in model radians.

Code that controls an arm (the teleop loop, a controller, the safety wrapper) is written against `Follower` /
`Leader`, so it runs unchanged on the real arm and in the sim:

    Follower                  Leader
    ├── RealFollower          └── RealLeader       real arms via lerobot (so101.hardware.adapters), deg <-> rad
    ├── MujocoFollower                             the MuJoCo sim (so101.sim.follower), radians natively
    └── SafeFollower                               wraps either: validates, clamps, limits the step (so101.safety)

These are Protocols: the classes don't inherit from them, they just have these members. Keys follow lerobot:
`"<joint>.pos"` for joint positions (radians), the camera name (`"wrist"`) for an HxWx3 image.

`make_follower` is the entry point for your own control code: the same call gives the sim or the real arm, wrapped in
`SafeFollower`.

    from so101 import make_follower

    with make_follower("sim") as arm:      # or "real": uses so101_config/arm_config.json
        obs = arm.get_observation()        # {"shoulder_pan.pos": ..., ..., "gripper.pos": ...} in radians
        arm.send_action({"wrist_flex.pos": 0.3})
"""

from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from so101.safety import SafeFollower, Workspace
    from so101.sim.follower import MujocoFollower


@runtime_checkable
class Follower(Protocol):
    @property
    def observation_features(self) -> dict[str, Any]: ...

    @property
    def action_features(self) -> dict[str, Any]: ...

    @property
    def is_connected(self) -> bool: ...

    def connect(self) -> None: ...

    def disconnect(self) -> None: ...

    def get_observation(self) -> dict[str, Any]:
        """Joint positions in radians (`"<joint>.pos"`), plus camera images."""
        ...

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        """Set joint targets in radians (a partial action only moves the given joints); returns what was sent."""
        ...


@runtime_checkable
class Leader(Protocol):
    @property
    def action_features(self) -> dict[str, Any]: ...

    @property
    def is_connected(self) -> bool: ...

    def connect(self) -> None: ...

    def disconnect(self) -> None: ...

    def get_action(self) -> dict[str, float]:
        """The leader's joint positions in radians (`"<joint>.pos"`)."""
        ...


def make_follower(
    kind: Literal["sim", "real"] = "sim",
    *,
    safe: bool = True,
    camera: bool = False,
    viewer: bool = False,
    control_hz: int = 30,
    scene: str | None = None,
    workspace: "Workspace | None" = None,
    joint_state: bool = False,
) -> "SafeFollower | MujocoFollower":
    """The follower to control, not connected yet: use it as a context manager (`with make_follower() as arm:`).

    kind: "sim" for the MuJoCo sim (`MujocoFollower`, needs the `sim` extra and the URDFs from
        `uv run so101-fetch-urdfs`), "real" for the real arm from so101_config/arm_config.json (`uv run so101-setup`).
    safe: wrap the follower in `SafeFollower` (limits from so101_config/safety.json), with its brake on. `safe=False` is only accepted
        for "sim"; the real arm always gets the safety layer.
    camera: put the wrist camera image in the observation as `"wrist"`.
    viewer: open the MuJoCo viewer ("sim" only; on macOS run your script with `mjpython` instead of `python`).
    control_hz: how often you call `send_action`. Each call advances the sim by 1/control_hz s, and `SafeFollower`
        needs it, for the real arm too, to brake near the edge of the workspace. Pace your loop at the same rate.
    scene: sim only: the scene file in so101_config/mujoco/ (default scene_box.xml; "so101.xml" for the arm alone). A
        scene of your own goes in that folder next to the generated so101.xml, which it includes.
    workspace: narrow the workspace from safety.json for this task (`SafeFollower(workspace=...)`); never widens it.
    joint_state: sim only: also report joint velocities (`"<joint>.vel"`, rad/s) and efforts (`"<joint>.effort"`, N·m)
        in the observation, e.g. for the Rerun `Visualizer`. The real arm's driver only reads positions.

    Exits with a hint when "real" is asked for before `so101-setup` has run.
    """
    if kind not in ("sim", "real"):
        raise ValueError(f'kind must be "sim" or "real", got {kind!r}')
    if kind == "real" and not safe:
        raise ValueError('make_follower("real", safe=False) is not allowed: the real arm always gets SafeFollower.')
    if kind == "real" and viewer:
        raise ValueError("viewer=True is only for the sim.")
    if kind == "real" and scene is not None:
        raise ValueError("scene is only for the sim.")
    if kind == "real" and joint_state:
        raise ValueError("joint_state is only for the sim: the real arm's driver only reads positions.")
    if workspace is not None and not safe:
        raise ValueError("workspace is applied by SafeFollower; it needs safe=True.")

    if kind == "sim":
        try:
            from so101.sim.follower import MujocoFollower
        except ModuleNotFoundError as e:
            if e.name != "mujoco":
                raise
            raise ImportError(
                'make_follower("sim") needs MuJoCo: install so101-core with the sim extra, e.g. '
                '`uv add "so101-core[sim] @ ..."` or `uv sync --extra sim`.'
            ) from e
        scene_arg = {} if scene is None else {"scene": scene}  # None: MujocoFollower's default scene
        robot = MujocoFollower(control_hz=control_hz, camera=camera, viewer=viewer, joint_state=joint_state, **scene_arg)
    else:
        from so101.config import load_config
        from so101.hardware.devices import make_follower_device
        from so101.utils.paths import VIS_CONFIG_PATH
        from so101.viz.config import VisualizationConfig

        config = load_config(roles=("follower",))
        vis = VisualizationConfig(VIS_CONFIG_PATH)  # the joint mapping between the arm's degrees and radians
        robot, _ = make_follower_device(config, camera, vis.joint_calibration)

    if not safe:
        return robot
    from so101.safety import SafeFollower

    return SafeFollower(robot, workspace=workspace, brake=True, control_hz=control_hz)

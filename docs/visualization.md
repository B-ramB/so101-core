# Visualization

All visualization uses [Rerun](https://rerun.io) (the `rerun-sdk` dependency, installed with `uv sync`).
`so101-view-urdf` and `so101-teleop` spawn the Rerun viewer window automatically; no separate install or server is
needed. The viewer shows the 3D models (driven by the URDFs and `visualization.json`), the wrist camera and the joint
plots. `so101-teleop --no-rerun` runs the arms without any visualization.

## Align the models: `so101-view-urdf`

```bash
uv run so101-view-urdf
```

Opens Rerun with the follower and leader models in the **calibration mid stance**, without any arm connected.
lerobot calibrates every joint around the middle of its range, so in that stance every body joint reads 0° and the
gripper reads 50 %. The models show what these readings look like after the joint mapping in
`so101_config/visualization.json`.

To align the models with your arms:

1. Put the real arm in its mid stance (the pose you held during calibration).
2. Compare it with the model in Rerun, joint by joint.
3. Edit `joints.<joint>.offset` (degrees, or percent for the gripper) or `invert` in `visualization.json` until the
   model matches. The file is reloaded while the command runs; stop it with `Ctrl+C`.

The same mapping is used by `so101-teleop`, so the models then follow the real arms correctly. It also converts the
arm's readings to model radians, the unit used everywhere else; see [units-and-joints.md](units-and-joints.md).

## Visualization settings: `visualization.json`

`so101_config/visualization.json` controls how the models and the wrist camera are drawn. It is copied from the
package defaults (`src/so101/defaults/visualization.json`) the first time a command needs it; keys missing from your
file are filled in from the defaults. Edit your own file for your setup, and only change the package defaults when
they should change for everyone. To start over, delete your file and it is copied again.

**The file is reloaded while `so101-teleop` and `so101-view-urdf` run**: edit, save, and Rerun updates within half
a second.

| Key | Meaning |
|---|---|
| `joints.<joint>.offset` / `invert` | Maps the real arm to the model: `model = ±real + offset` (degrees, gripper in %). For example `joints.wrist_roll.offset` when the model's wrist zero differs from the real arm. |
| `wrist_camera.parent_link`, `xyz_m`, `rpy_deg` | Where the camera is mounted (default on `gripper_link`). |
| `wrist_camera.roll_about_view_axis_deg` | Rotates the camera (and its image) around its viewing direction, to match the camera's zero orientation to the wrist. |
| `wrist_camera.fov_y_deg` | Vertical field of view used for the projection. |
| `wrist_camera.image_plane_distance_m` | How far from the camera the image is drawn. |
| `leader_model_offset_m` | Where the leader model is drawn next to the follower. |

## The workspace and its zones

The 3D view shows the workspace from `safety.json` that `SafeFollower` uses, narrowed by the task's own workspace when it
has one (see [safety.md](safety.md#the-workspace-keeping-the-arm-off-the-table)). Only bounds that are set are drawn.

| Entity | What it shows |
|---|---|
| `workspace/edge` | The bounds: a plane for x, y and z, a cylinder for `r_min` and `r_max` |
| `workspace/braking` | Outline of the layer where the arm slows down, for a reference speed of 30 cm/s (7 cm with `brake` 0.15). It fills with **orange** while that bound slows or stops the arm |
| `workspace/touch` | **Blue** outline of the layer past the bound where only the fingertips may come (`touch_depth`) |
| `workspace/points` | The checked points with their clearance radius |

The points are **grey** when free, **amber** while a bound slows them, **red** at a bound and **blue** when a fingertip is
past it. Hide any entity with the eye icon in the viewer.

**Try out a workspace:** run `uv run so101-view-urdf` and edit `workspace` and `workspace_limit` in `safety.json`. The
drawing follows within half a second, without an arm. An invalid file prints why and keeps the last valid drawing.
`so101-teleop` reads the limits only when it starts, so they never change while the arm moves.

In your own control loop, pass the `SafeFollower` to the visualizer: `Visualizer(..., safety=arm)`. In code,
`arm.workspace_status()` tells which bound and which point limited the last command, and the state of every point.

## Joint plots: what goes in and what comes out

The Rerun view of `so101-teleop` (`so101.viz.rerun_arm.Visualizer`) plots every joint, next to the 3D models and the
wrist camera, in three tabs:

| Tab | Series | |
|---|---|---|
| Position (rad) | `command` (labelled `leader` in teleop) | what the control loop asked for |
| | `sent` | what reached the arm: `send_action`'s return value, after `SafeFollower` |
| | `measured` | what the arm reports |
| Velocity (rad/s) | `command`, `sent`, `measured` | the same three, differentiated over time |
| | `reported` | the arm's own velocity reading, when it gives one (the sim with `joint_state=True`) |
| Effort (N·m) | `reported` | the actuator's effort, when the arm gives it (the sim; the tab appears with the first value) |

How to read them:

- **command vs sent**: where `SafeFollower` changed a command: clamped to a soft limit, cut to `max_step` per command
  (with the defaults, 0.17 rad × 30 Hz = 5.1 rad/s), or changed to stay inside the workspace.
- **sent vs measured**: how the arm follows: lag, overshoot, a joint that stalls. In the sim a joint that can't keep
  up shows its effort at the actuator limit (±2.94 N·m).
- **measured vs reported velocity**: they answer different questions. The measured one is a finite difference: the
  average speed over the last control step. The reported one is the speed at the moment of the reading. In the sim the
  stiff servo rushes to each new target and slows down as it gets there, so under a steady ramp the reported speed is
  steady but lower than the average (0.95 vs 1.47 rad/s for 0.05 rad per step). Under jumpy commands the joint
  overshoots within a step, and the two can even point opposite ways.

The real arm's driver (lerobot) only reads positions, so on the real arm there is no `reported` velocity or effort.

The plots show the last 10 s up to the time cursor, so they scroll while the arm moves. Entities, on the `time`
timeline (seconds): `joints/<joint>/{position,velocity}/{command,sent,measured}`, `joints/<joint>/velocity/reported`,
`joints/<joint>/effort/reported`.

### In your own control loop

```python
from so101 import make_follower
from so101.viz.rerun_arm import Visualizer

with make_follower("sim", joint_state=True) as arm:
    # save=Path("run.rrd") too; safety=arm draws the workspace
    viz = Visualizer(leader_model=False, command_label="requested", app_id="my_controller", safety=arm)
    for step in range(300):
        action = {"wrist_flex.pos": ...}
        sent = arm.send_action(action)
        viz.log_step(arm.get_observation(), action, sent)   # t=arm.robot.data.time for a sim faster than real time
viz.close()
```

`examples/joint_control.py --rerun` does this; with `--amplitude 2` the safety layer clips and command and sent
part ways. `Visualizer(spawn=False, save=...)` writes a `.rrd` file without a viewer (`uv run rerun file.rrd` opens
it).

`t` is the time of the step in seconds, by default the wall clock since the first step. When the sim doesn't run in
real time, pass the sim's clock (`MujocoFollower.data.time`; `arm.robot` under `SafeFollower`). Don't use
`step / hz`: a sim step is 17 physics steps of 2 ms, so 34 ms at 30 Hz, and the velocities would come out 2 % off.

To show more, extend this visualizer instead of writing a second one: pass `extra_views` (Rerun views or containers,
shown as tabs next to the joint plots), and log your own data to `viz.recording` right after `log_step`, which set the
time. so101-rl's `so101-rl-play` adds its policy's actions and goal this way.


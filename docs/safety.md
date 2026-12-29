# Safety: `SafeFollower`

`so101.safety.SafeFollower` wraps a follower, real or sim, and checks every command before it reaches the arm.
`so101-teleop` always uses it (real arm and `--sim`), and `so101.make_follower()` returns the follower wrapped in it
(see [use-in-your-project.md](use-in-your-project.md)). To wrap a follower yourself:

```python
from so101.safety import SafeFollower
from so101.sim.follower import MujocoFollower

with SafeFollower(MujocoFollower(viewer=True)) as robot:      # or SafeFollower(real_follower)
    robot.send_action({"elbow_flex.pos": 3.0})   # far beyond the limit: moves 0.17 rad towards it
    robot.last_clipped                           # {"elbow_flex.pos": (3.0, 0.17)}
```

`SafeFollower` is itself a `so101.robot.Follower`, so a controller works the same with or without it. Like everything
in so101, its values are **model radians** (see [units-and-joints.md](units-and-joints.md)).

## What already protects the arm, and what `SafeFollower` adds

This was checked in lerobot 0.6.1, the version this repo uses.

| Protection | Without SafeFollower | With SafeFollower |
|---|---|---|
| Calibration writes `Min/Max_Position_Limit` to each motor, so the firmware clamps goals to the calibrated range | ✅ But a `wrist_roll` calibrated over 0–4095 is a full turn, so in practice it has no limit | ✅ |
| Gripper torque limited to 50 % | ✅ | ✅ |
| Software clamp to the calibrated range | ❌ Not in degrees mode (lerobot's default `use_degrees=True`). `_unnormalize` clamps only the ±100 and 0–100 modes | ✅ clamp to the soft limits |
| Per-command step limit (`max_relative_target`) | ❌ Exists but off by default (`None`) | ✅ `max_step` |
| NaN, inf or a wrong joint name | ❌ Fails deep in the motor-bus code. The `finally: disconnect()` then disables torque and the arm drops | ✅ Rejected before anything is sent |
| Torque off at disconnect (end of teleop, Ctrl+C, an error) | ❌ The arm drops | ✅ Moves to `rest_pose` first |
| Soft limits tighter than the calibration (table, cables, self-collision) | ❌ | ✅ `joint_limits` |
| Keeping the gripper, wrist and elbow above the table | ❌ | ✅ `workspace` |
| The same protection in the sim | ❌ | ✅ |

On each `send_action`, in this order:

1. **Validate.** Every key must be `"<joint>.pos"` for a joint in `so101.conventions.JOINTS`, and every value must be a
   finite number. Otherwise it raises `UnsafeActionError` (a `ValueError`) and **sends nothing**, not even the valid
   joints of that action.
2. **Clamp** each joint to its soft limits (`joint_limits`).
3. **Limit the step:** the target changes by at most `max_step` compared with the last target sent. At `connect()`,
   that is the arm's current position. A far target is reached over several commands, not in one jump.
4. **Slide along the workspace.** If the new targets would take a checked point of the arm out of the Cartesian
   `workspace` (see below), the nearest targets inside it are sent instead, and `last_held` is True: the workspace
   changed this command. If the arm is already outside (e.g. it was under the table height at `connect()`), moves that
   don't take it further out pass, so it can always move back in. See
   [At the edge](#at-the-edge-slide-or-hold). With the brake on, the arm also slows down near the edge, see
   [Braking](#braking-near-the-edge).
5. **Forward** the result. A partial action moves only the joints it names. `last_clipped` records
   `"<joint>.pos" -> (requested, sent)` for each joint the last command changed. A warning is logged at most once per
   second.

## The limits: `so101_config/safety.json`

The file is created from the package defaults (`src/so101/defaults/safety.json`) the first time a `SafeFollower` is made.
Keys missing from your file are filled in from the defaults (except within `rest_pose`, see
[below](#the-rest-pose-before-torque-off)). Invalid limits (min ≥ max, a missing or unknown joint, `max_step` ≤ 0, a
`rest_pose` outside `joint_limits`) are rejected at load with an error that names the file. The file is read at startup, so restart
`so101-teleop` after editing it.

Defaults, in radians (degrees in brackets):

| Joint | Model range | Soft limits | `max_step` |
|---|---|---|---|
| shoulder_pan | ±1.92 (±110°) | ±1.82 (±104°) | 0.17 (10°) |
| shoulder_lift | ±1.75 (±100°) | ±1.64 (±94°) | 0.17 |
| elbow_flex | ±1.69 (±97°) | ±1.59 (±91°) | 0.17 |
| wrist_flex | ±1.66 (±95°) | ±1.55 (±89°) | 0.17 |
| wrist_roll | −2.74 … 2.84 (−157° … 163°) | −2.6 … 2.7 (−149° … 155°) | 0.17 |
| gripper | −0.17 … 1.75 | −0.12 … 1.69 | 0.38 (≈ 20 % of the range) |

The soft limits are the model's joint range minus about 0.1 rad. `max_step` 0.17 rad per command is about 300°/s at
30 Hz. It is a limit **per command**, so a faster loop moves faster.

### Choosing your own limits

1. Run `uv run so101-teleop` (or `--sim` first, to try it out).
2. Move the leader slowly to the edges of the workspace you consider safe: just above the table, before the cables
   pull, before the arm hits itself.
3. Read each follower joint's value (in radians) from the joint plots in Rerun at those edges.
4. Write them, with a small margin, into `so101_config/safety.json` → `joint_limits`, and restart.

To see the Cartesian workspace while you choose it, run `uv run so101-view-urdf` and edit `workspace` in `safety.json`:
the 3D view follows. While you drive, the same view shows which bound slows the arm. See
[visualization.md](visualization.md#the-workspace-and-its-zones).

The limits bound the **targets**. The servos overshoot a target a little: in the sim, up to about 0.085 rad (5°)
during a full-speed move into a limit. Keep a margin to anything you must not touch.

## The workspace: keeping the arm off the table

Joint limits can't keep the gripper off the table: its height depends on all the joints together. The `workspace`
block of `safety.json` bounds where the arm may go, in metres in the arm's **base frame**: base_link at the origin,
x forward, z up, and the table at z = 0.

```json
"workspace": {"z_min": 0.01, "z_max": null, "x_min": null, "x_max": null,
              "y_min": null, "y_max": null, "r_min": null, "r_max": null}
```

Each bound is optional (`null` = no limit). `r` is the horizontal distance from the base's z axis, √(x² + y²), so
`r_max` is a maximum reach and `r_min` keeps the arm away from its own base column. The default only sets
`z_min = 0.01`: 1 cm above the table.

**Which points are checked.** `so101.kinematics.ArmPoints` computes them from the joint targets with numpy forward
kinematics, no mujoco, so it runs with the real arm too. The joint origins come from the follower URDF in use (read
with yourdfpy): the stock one from `so101-fetch-urdfs`, or your own (`so101-urdf import`, see
[setup.md](setup.md#your-own-urdfs-so101-urdf)), so an arm with longer links gets its own points. Before the URDFs are
fetched, the safety checks fall back to a copy of the stock follower URDF shipped in the package
(`so101/defaults/so101.urdf`) and print a warning. The points, their offsets and clearance radii are in
`so101/defaults/kinematics.json` (or your checked copy of it). With a URDF they were not checked against, the safety
checks print a warning until `uv run --extra sim so101-urdf check` passes. The joint limits in `safety.json` must lie
inside the URDF's joint ranges; `SafetyLimits.load()` raises otherwise.

| Point | Where | Clearance radius |
|---|---|---|
| `elbow` | elbow_flex axis | 3 cm (servo housing) |
| `wrist` | wrist_flex axis | 3 cm (servo housing) |
| `gripper_frame` | the URDF's gripper-tip frame | 0 |
| `fixed_jaw_tip`, `moving_jaw_tip` | the ends of the two jaws (the moving one follows the gripper joint) | 0 |
| `gripper_1` … `gripper_13` | around the gripper body and the fixed jaw, on its collision meshes | 0 |
| `moving_jaw_1` … `moving_jaw_9` | around the moving jaw, on its collision mesh | 0 |

The points within 3 cm of a jaw tip, on the same rigid part, are the **fingertips** (`ArmPoint.fingertip`): the two jaw
tips, `gripper_frame`, `gripper_13` and `moving_jaw_7` to `moving_jaw_9`.

A point passes when the sphere of its radius fits inside the workspace. These are points, not the full arm shape, but
no part of the gripper sticks out more than 4 mm past them, in any direction and at any opening. Of 13,935 random poses
(within the default soft limits) that pass `z_min = 0.01`, none had a collision mesh lower than 8 mm above z = 0, so the
gripper can't touch the table while every point is above `z_min`. Keep `z_min` at 0.01 or more.

The upper arm and the servos at the elbow and wrist are only covered by the two 3 cm spheres. That is enough for the
table and for `r_max`, but against a side or top limit (`x`, `y`, `z_max`) they can stick out up to about 2 cm in some
folded poses. Put those limits 2 cm before a real wall.

Two more margins are on your side: the URDF puts the bottom of the base 2.4 mm below z = 0, so z = 0 is 2.4 mm above a
real table, and the targets are checked, so a servo's overshoot (above) comes on top.

**Setting it for your setup.** Measure the height of anything under the arm's reach relative to the table the base
stands on (a mat, a fixture), add a margin, and set `z_min`. Use `x_min` / `y_min` / `y_max` for a wall or a
neighbouring device, `r_max` to stay within a mat. Try it with `so101-teleop --sim`: push the leader down into the table
and the follower stays just above it.

### At the edge: slide or hold

```json
"workspace_limit": {"mode": "slide", "brake": 0.15, "touch_depth": 0.01, "touch_speed": 0.02}
```

| `mode` | When a command would leave the workspace |
|---|---|
| `"slide"` (default) | the arm goes to the nearest target inside it, so it follows the leader along the table or a wall |
| `"hold"` | every joint in the command keeps its previous target, the gripper too, until a command fits again |

How sliding works:

- **Nearest** is measured at the gripper tip: its position, plus a little orientation and joint distance. Pressing the
  leader 3 cm below the table leaves the follower above the same spot, with the gripper turned the same way.
- **The gripper keeps working.** Opening stops where the jaw would leave the workspace; the arm does not move for it.
  Closing may move the arm, e.g. lift it when the jaw swings down, but only when it doesn't fit otherwise.
- **A partial action still moves only the joints it names.** `{"gripper.pos": 0.0}` on its own never lifts the arm: the
  gripper closes as far as it fits.
- **Detour.** The search starts from the previous target, so the arm moves gradually, but it can settle behind an
  obstacle or in a corner. When it has settled more than 2 cm from the request, it also searches from the requested
  pose, and moves there when that ends much nearer.
- **Safety net.** The search gets 15 ms per command. Without an answer inside the workspace by then, the command is held.
  After a search that took too long the next one covers a smaller step, so a slow computer makes the arm slower.

In a box with walls on all sides the arm can still get stuck in a corner. Move the leader back to get it out.

**A task's own workspace.** A task (an RL environment, a demo script) can narrow the workspace for itself, never
widen it:

```python
from so101.safety import SafeFollower, Workspace

robot = SafeFollower(follower, workspace=Workspace(z_min=0.05, r_max=0.45))
robot.limits.workspace     # safety.json's workspace tightened by the task's: each bound is the stricter of the two
```

`SafetyLimits.with_workspace(...)` and `Workspace.tightened(...)` do the same. A task that keeps its own joint targets
(e.g. an RL policy's action → target mapping) can apply the same rule itself with `so101.safety.leaves_workspace`,
so `SafeFollower` never has to change its commands.

### Braking near the edge

Only the targets are kept inside the workspace. The servos lag behind a fast target and then overshoot it, so without
a brake an arm that is dragged fast along the table touches it. `so101-teleop` and `make_follower` therefore slow the
arm down near the edge:

- **Distance.** One command may take away at most `brake` (15 %) of the distance left between a checked point and a
  bound. The arm slows down gradually and does not bounce at the edge.
- **Joint speed.** At the edge no arm joint moves faster than 1 rad/s (57°/s), and 0.3 rad/s more for every cm of
  distance. Past that, all arm joints slow down by the same factor.
- **Moving away** from the edge is not slowed. The gripper joint has no speed limit of its own.

| `brake` | |
|---|---|
| `0` | off: the arm stops at the edge at full speed |
| `0.15` (default) | in the sim, moving the leader down at 30 cm/s, the arm reaches the edge after about 0.8 s |
| lower, e.g. `0.08` | smoother but slower |
| higher, e.g. `0.3` | faster, with more overshoot |

`brake` is given for 30 commands per second and scaled to the actual rate (`--hz`, or `control_hz`), so the arm brakes
about the same at 60 Hz. It is ignored with `"mode": "hold"`.

In the sim, dragging the gripper along the table with the leader 3 cm below it, at 10 to 90 cm/s, did not touch the
table in any of 108 drags while the leader moved. Without the brake it did in 71, with up to 219 N. The real servos can lag more than the simulated
ones: start slowly, and raise `z_min` if the gripper still touches.

A `SafeFollower` you create yourself does not brake and does not [touch](#touching-a-surface-slowly), so a policy trained without it behaves the same. Turn it on with:

```python
SafeFollower(follower, brake=True, control_hz=50)   # control_hz: how often you call send_action (default: 30, or the sim's rate)
```

### Touching a surface, slowly

With a hard stop 1 cm above the table the gripper can't pick up anything flat. So the **fingertips** may go a little
past every bound (x, y, z and r), but only slowly. All other points still stop at the bound itself.

| Setting | |
|---|---|
| `touch_depth` (0.01 m) | how far past a bound the fingertips may go. `0` turns it off |
| `touch_speed` (0.02 m/s) | how fast at most, however fast the leader moves and at any loop rate |

**Put every bound `touch_depth` before the real surface.** The default `z_min = 0.01` already does that for the table at
z = 0. For a wall at x = 0.33, set `x_max = 0.32`. If you raise `touch_depth`, move the bounds along with it.

- **Moving along the surface.** When the gripper moves along a bound faster than about 5 to 10 cm/s, the fingertips go
  back to the bound. Pressing slowly lets them through again.
- **Closing the gripper.** Near a bound it closes slowly, at 1 rad/s or less. The arm is only lifted when the jaws can't
  close any further otherwise; lifting first would make them close above a flat object.

In the sim, with the leader pressing 1 cm into the table, the arm picked up a 2 × 2 cm block of 15, 20 and 30 mm high from
all of 15 places, and one of 10 mm from 6. Without the touch it picked up none. The 10 mm block is as hard without any
safety rules (6 to 9 of 15); 5 mm did not work at all. The arm lands on the table with about 7 N, and pressed with up to
39 N when the gripper stood tilted.

> [!WARNING]
> The touch is only as gentle as the bound is accurate. On the real arm, [measure the table](#measuring-the-table)
> first. Set `touch_depth` to 0 until you have.

### Measuring the table

```bash
uv run --extra sim so101-measure-table --sim   # try it in the sim first
uv run so101-measure-table                     # on the real arm; only the follower has to be connected
```

The model has the table at z = 0, but the bottom of the base is 2.4 mm lower and calibration errors add more. This
command lowers the closed gripper at 1 cm/s on 3 × 3 spots within 35 cm of the base. On the table the arm stays
behind its target: at 3 mm more than while moving freely it stops, lifts and goes to the next spot. It only needs the
joint positions.

- **Before you start:** clear the table, put something soft on it the first time, and keep a hand near the power switch.
- **The result** is the height per spot. The **highest** one counts, so the arm presses into the table nowhere. It warns
  when the spots differ by more than 4 mm: that points to a calibration error or a tilted table.
- **It asks before it writes** `z_min` = height + `touch_depth` to `safety.json` (with `touch_depth` 0: height + 1 cm).
- **Limits:** the joint limits, `max_step` and the other bounds apply. Instead of `z_min` it stops 3 cm below the expected
  table, and ends with an error when it found nothing.

In the sim it was at most 0.7 mm too low, for tables from 20 mm below to 10 mm above z = 0. The arm pressed with up to
36 N. With one or three joints 1.5° off it measured 2.7 to 7.3 mm too low, depending on the spot. That is where the model,
with the same error, believes the table is, so it still fits the arm at the highest spot. At the lower ones the
fingertips stop a few millimetres above the table.

Measure again after a new calibration, or when the arm or the table moved. `so101-rl` compares `z_min` with the
workspace a policy was trained with, and warns when it differs.

## The rest pose before torque off

`disconnect()` turns the servos' torque off, so the real arm drops. `SafeFollower.disconnect()` therefore first moves
the arm to `rest_pose` in `safety.json`, a pose where it can stay without torque, and only then disconnects:

```json
"rest_pose": {"shoulder_pan": 0.0, "shoulder_lift": -1.6, "elbow_flex": 1.55,
              "wrist_flex": 0.9, "wrist_roll": -1.571, "gripper": 0.0}
```

The default is the arm folded onto its base: upper arm back, forearm forward, wrist bent down, the jaws a few
centimetres above the table. In the sim it stays there with torque off, settling up to ~0.15 rad onto its stops.
Every joint must be present and inside `joint_limits`. Unlike the other blocks, a `rest_pose` in your file is used as
a whole, not filled in joint by joint from the defaults: a pose mixed from two arms is not a pose. If you tighten
`joint_limits` so that the default rest pose falls outside them, the file is rejected until you set your own.

`so101-teleop` always ends this way: at the end, after `Ctrl+C`, and after an error such as an `UnsafeActionError`.
Press `Ctrl+C` again to skip the move. In your own code:

```python
robot.rest()                    # move there now; True when every joint is within 0.05 rad
robot.disconnect()              # rest(), then torque off: also what `with SafeFollower(...)` does on exit
robot.disconnect(rest=False)    # torque off right away
```

`rest(timeout_s=5.0, tolerance=0.05)` sends `rest_pose` through the normal `send_action` path, so the soft limits,
`max_step` and the workspace apply. It sends 10 commands per second (`so101.safety.REST_HZ`): with the default
`max_step` that is at most 1.7 rad/s (≈ 100°/s), and every joint arrives within the 5 s timeout. It stops when
every observed joint is within `tolerance` of the pose, or at the timeout with a warning naming the joints that are
off (e.g. the arm is blocked, or the workspace is in the way). If the move itself fails, e.g. because the bus failed, the
error is logged and the arm is still disconnected.

### Measuring your own rest pose

The default fits a typical calibration; your arm, calibration and joint mapping can differ. Measure it on your arm:

**With `so101-setup`** (easiest). Right after the follower calibration, or any time with:

```bash
uv run so101-setup --rest-pose
```

Hold the follower: its torque turns off. Fold it by hand onto its base into a pose where it stays put, let go, press
Enter. The joints are read through the same joint mapping as teleop (`visualization.json` → `joints`) and written to
`safety.json` → `rest_pose`. A folded arm often rests on a mechanical stop, beyond the soft limits; those joints are
stored 0.02 rad inside them, and the arm settles the last bit itself when its torque goes off. It warns when the pose
is outside the `workspace` (the move would be held before it arrives).

**With teleop and Rerun**, as in [Choosing your own limits](#choosing-your-own-limits):

1. Run `uv run so101-teleop` (or `--sim` first, to try it out).
2. With the leader, fold the follower slowly onto its base, into a pose where it would stay without torque.
3. Read each follower joint's value (in radians) from the joint plots in Rerun.
4. Write them into `so101_config/safety.json` → `rest_pose` (every joint, inside `joint_limits`), and restart.
5. Stop with `Ctrl+C` and check that the arm folds there and stays put when the torque goes off.

If you change the joint mapping in `visualization.json` later, measure the rest pose again: the same radians then
mean a different real pose.

## What it does not protect against

- **Collisions** with objects, people or the arm itself. The `workspace` covers the table (and walls, as box bounds),
  for the checked points only: a part of the arm between them can still touch an obstacle. Sliding along the
  edge knows nothing about objects either. Self-collision and obstacle checks are not implemented.
- **Speed over time.** `max_step` is per command, not per second. Only the [brake](#braking-near-the-edge) near the edge
  of the workspace takes the time between commands into account.
- **Torque off at the end.** `disconnect()` moves the arm to `rest_pose` first (see
  [above](#the-rest-pose-before-torque-off)), but the torque still goes off afterwards. If the bus fails, the move
  fails too and the arm drops. A rest pose that is not stable without torque, a move blocked by an obstacle (it
  times out), `Ctrl+C` during the move, or `disconnect(rest=False)` also leave the arm unsupported. A follower used
  without `SafeFollower` drops as before.

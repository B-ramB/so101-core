# so101 documentation

- [Setup](setup.md): set up and calibrate the arms, fetch the URDFs, serial port access, teleoperate.
- [Visualization](visualization.md): Rerun, aligning the models with the real arms, `visualization.json`.
- [Units and joints](units-and-joints.md): model radians, the standard unit, and how they map to the real arm.
- [Simulation](simulation.md): the MuJoCo follower model, the viewer and teleoperating the sim with the leader.
- [Safety](safety.md): `SafeFollower`, soft joint limits, step limits, the workspace (table), the rest pose before
  torque off, and what it does not protect against.
- [Use in your project](use-in-your-project.md): install so101 in another project, `make_follower` for your control
  code, going from the sim to the real arm, where its files live, pinning and updating.
- [Development](development.md): running the tests and lint, markers, CI.

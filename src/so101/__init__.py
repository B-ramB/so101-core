"""Core package for the SO-101 arm: setup, teleoperation, simulation and visualization.

Control code starts at `make_follower` (`so101.robot`): the sim or the real arm, behind `SafeFollower`.
"""

from so101.robot import make_follower

__all__ = ["make_follower"]
__version__ = "0.2.0"

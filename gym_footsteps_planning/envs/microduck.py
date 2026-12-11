"""Microduck: FootstepNet for Pollen Robotics' small biped (~25 cm, 14 servos).

The footstep contract Microduck's footstep-tracking policy is trained against (pollen-robotics/microduck_rl,
`src/mjlab_microduck/footsteps.py` — keep the two in step) and the env built on it.

A footstep is the planar pose (dx, dy, dθ) of the LANDING foot in the frame of the SUPPORT foot, both frames being
the sole centre on the floor (7 mm ahead of the robot's `*_foot` site), x forward, yaw the foot's heading. The
planner's action is that pose relative to the NEUTRAL landing pose — feet parallel, FEET_SPACING apart — written as
if the support foot were the right one (a left support mirrors dy and dθ), exactly as for Sigmaban.

Scaled from Sigmaban: a 54 x 41 mm sole and 95 mm stance (Sigmaban 140 x 80, 150 mm), steps up to 5 cm forward and
back, 2 cm sideways and 30° (the step size a person found right on the robot; the tracking policy trains up to 6 cm),
start and goal within ±1 m (Sigmaban ±2 m: with ~2.5x shorter steps that keeps episodes under 50 steps), a 2 cm / 5°
goal tolerance (~1/3 foot, like Sigmaban's 5 cm on 14 cm), and the obstacle 15 cm ahead of the goal, radius up to
12 cm (a 70 mm ball and then some).
"""

import math

import numpy as np

from gym_footsteps_planning.envs.footsteps_planning_env import FootstepsPlanningEnv

FEET_SPACING = 0.095  # [m] between the sole centres, neutral stance (straight walking)
SOLE_LENGTH = 0.054  # [m]
SOLE_WIDTH = 0.041  # [m]
SOLE_CENTER_IN_SITE = (0.007, 0.0)  # [m] sole centre in the robot's left_foot / right_foot site frame

MAX_DX_FORWARD = 0.05  # [m]
MAX_DX_BACKWARD = 0.05  # [m]
MAX_DY = 0.02  # [m] around the neutral spacing, both ways
MAX_DTHETA = math.radians(30)  # [rad]

ENV_ID = "microduck-footsteps-any-obstacle-multigoal-v0"
MAX_EPISODE_STEPS = 50

OPTIONS = {
    "max_dx_forward": MAX_DX_FORWARD,
    "max_dx_backward": MAX_DX_BACKWARD,
    "max_dy": MAX_DY,
    "max_dtheta": MAX_DTHETA,
    "tolerance_distance": 0.02,
    "tolerance_angle": math.radians(5),
    "has_obstacle": True,
    "obstacle_max_radius": 0.12,
    "obstacle_position": np.array([0.15, 0.0], dtype=np.float32),
    "foot": "any",
    "foot_length": SOLE_LENGTH,
    "foot_width": SOLE_WIDTH,
    "feet_spacing": FEET_SPACING,
    "shaped": True,
    "multi_goal": True,
    "area": 1.0,
}


def to_support_frame(step, support_is_left: bool):
    """Neutral-relative planner step (right-support convention) → landing pose in the support foot frame."""
    dx, dy, dth = step
    if support_is_left:
        dy, dth = -dy, -dth
    return dx, dy + (-FEET_SPACING if support_is_left else FEET_SPACING), dth


def to_neutral_frame(pose, support_is_left: bool):
    """Landing pose in the support foot frame → neutral-relative planner step (right-support convention)."""
    dx, dy, dth = pose
    dy -= -FEET_SPACING if support_is_left else FEET_SPACING
    if support_is_left:
        dy, dth = -dy, -dth
    return dx, dy, dth


class MicroduckAnyObstacleMultiGoalEnv(FootstepsPlanningEnv):
    """Either foot to a random goal within ±1 m, around a random obstacle — the env Microduck's planner is trained on."""

    def __init__(self, train=False, visualize=False, render_mode="human", options=None):
        super().__init__(options={**OPTIONS, **(options or {})}, train=train, visualize=visualize,
                         render_mode=render_mode)

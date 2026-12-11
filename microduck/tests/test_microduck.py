"""Microduck's footstep conventions and env: a sign slip here makes the robot step to the wrong side, and a wrong
option silently trains a planner for another robot."""

import math

import gymnasium as gym
import numpy as np
import pytest

import gym_footsteps_planning  # noqa: F401  (registers the envs)
from gym_footsteps_planning.envs import microduck as M


@pytest.mark.parametrize("left", [False, True])
def test_neutral_and_support_frames_roundtrip(left):
    step = (0.03, -0.01, 0.2)
    back = M.to_neutral_frame(M.to_support_frame(step, left), left)
    assert all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(step, back))


def test_neutral_step_is_parallel_feet_at_spacing():
    assert M.to_support_frame((0, 0, 0), support_is_left=False) == (0, M.FEET_SPACING, 0)  # left lands at +y
    assert M.to_support_frame((0, 0, 0), support_is_left=True) == (0, -M.FEET_SPACING, 0)


def test_registered_env_is_microducks():
    env = gym.make(M.ENV_ID).unwrapped
    o = env.options
    assert (o["max_dx_forward"], o["max_dy"], o["feet_spacing"], o["area"]) == (0.05, 0.02, 0.095, 1.0)
    assert np.allclose(env.action_space.high, [0.05, 0.02, math.radians(30)])
    assert gym.spec(M.ENV_ID).max_episode_steps == M.MAX_EPISODE_STEPS


def test_area_and_obstacle_options_are_honoured():
    env = M.MicroduckAnyObstacleMultiGoalEnv()
    for seed in range(20):
        env.reset(seed=seed)
        assert np.all(np.abs(env.target_foot_pose[:2]) <= 1.0)  # ±1 m, not the default ±2 m
        assert np.all(np.abs(env.simulator.support_pose()[:2]) <= 1.0 + M.FEET_SPACING)
    assert np.allclose(env.options["obstacle_position"], [0.15, 0.0])  # not overwritten by the 0.3 m default

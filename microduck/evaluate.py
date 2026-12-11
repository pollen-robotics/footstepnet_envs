"""Watch / evaluate a trained Microduck FootstepNet: success rate and steps to goal.

  uv run python microduck/evaluate.py [MODEL.zip | RUN_DIR] [--episodes 20] [--headless]

MODEL defaults to the newest logs/crossq/<env>_*/ run, taking best_model.zip, else the latest rl_model_*_steps.zip.
The window shows the footsteps (older = fainter), the goal foot (outline) and the obstacle, zoomed for Microduck's
small feet; --headless prints the numbers only (no display needed). `enjoy_sbx.py` works too, without the numbers.
"""

import argparse
import math
import os
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("model", nargs="?", default=None)
ap.add_argument("--episodes", type=int, default=20)
ap.add_argument("--headless", action="store_true")
ap.add_argument("--zoom", type=float, default=350.0, help="pixels per metre (FootstepNet default 200)")
ap.add_argument("--pause", type=float, default=0.15, help="seconds between steps in the window")
ap.add_argument("--seed", type=int, default=0)
A = ap.parse_args()
if A.headless:
    os.environ["SDL_VIDEODRIVER"] = "dummy"

from models import find_model  # noqa: E402
from sbx import CrossQ  # noqa: E402

from gym_footsteps_planning.envs.microduck import MAX_EPISODE_STEPS, MicroduckAnyObstacleMultiGoalEnv  # noqa: E402

path = find_model(A.model)
print(f"model: {path}")
env = MicroduckAnyObstacleMultiGoalEnv()
env.simulator.pixels_per_meter = A.zoom
model = CrossQ.load(path)

succ, steps = [], []
for ep in range(A.episodes):
    obs, _ = env.reset(seed=A.seed + ep)
    for t in range(MAX_EPISODE_STEPS):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        if not A.headless:
            env.simulator.render()
            time.sleep(A.pause)
        if terminated:
            break
    succ.append(terminated)
    steps.append(t + 1)
    print(f"episode {ep:3d}: {'reached' if terminated else 'FAILED '} in {t + 1:2d} steps")
    if not A.headless:
        time.sleep(1.0)

s = np.array(succ)
print(f"\nsuccess {100 * s.mean():.0f}% ({s.sum()}/{len(s)}), steps when reached: "
      f"mean {np.mean(np.array(steps)[s]) if s.any() else math.nan:.1f}")

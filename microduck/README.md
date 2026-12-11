# FootstepNet for Microduck

FootstepNet retrained for [Microduck](https://github.com/pollen-robotics/microduck), Pollen Robotics' small biped
(~25 cm, 14 servos). Given the support foot, a goal foot pose and an obstacle, it plans the next footstep. It is
called again at every touchdown, so the robot always plans from where its foot actually landed.

On the robot, a separate RL policy places the feet on these footsteps:
[`microduck_rl`](https://github.com/pollen-robotics/microduck_rl), task `Mjlab-Footsteps-Flat-Backlash-MicroDuck`.
This folder covers only the planner. The full story (measurements, tracking policy, runtime, robot tests) is in
microduck_rl `docs/footsteps_policy.md`.

## Results (the planner in use)

| | |
|---|---|
| steps | up to 5 cm forward and back, 2 cm sideways, 30° turn, relative to the neutral stance |
| goals | anywhere within ±1 m of the start, either foot, around a disc obstacle of radius up to 12 cm |
| success | 99–100 % of random goals (300 episodes), 22 steps to goal on average |
| training | 1 M steps (CrossQ, upstream hyperparameters); it plateaus at ~0.5 M, so the default 15 M are not needed |
| network | 8 → [384, 256] → 3, about 100 k parameters; one step costs microseconds |

An earlier run with 10 cm steps reached 100 % in 13.5 steps. On the robot, 10 cm steps looked too long, so the 5 cm
version is the one in use.

## What this fork changes

- **Upstream code** (generic, could go back to Rhoban): an `area` option for the start/goal sampling square
  (default 2.0 m, as before), and the obstacle and ball envs no longer overwrite a caller's `obstacle_position`.
- **`gym_footsteps_planning/envs/microduck.py`:** Microduck's geometry, limits and footstep conventions, and the
  env `microduck-footsteps-any-obstacle-multigoal-v0`, registered with a 50-step cap. Its options:

  | option | Microduck | Sigmaban |
  |---|---|---|
  | sole | 54 × 41 mm | 140 × 80 mm |
  | stance width | 95 mm | 150 mm |
  | steps (fwd/back, side, turn) | 5/5 cm, 2 cm, 30° | 8/3 cm, 4 cm, 20° |
  | start and goal area | ±1 m | ±2 m |
  | goal tolerance | 2 cm, 5° | 5 cm, 5° |
  | obstacle | 15 cm ahead of the goal, radius ≤ 12 cm | 30 cm ahead, radius ≤ 25 cm |

- **`hyperparams/crossq.yml`:** an entry for that env, identical to Sigmaban's.
- **`microduck/`:**
  - `evaluate.py`: success rate and a viewer zoomed for Microduck's small feet;
  - `export_onnx.py`: exports the ONNX the robot runs, with two checks;
  - `planner.py`: the reference planning loop around the ONNX (numpy + onnxruntime);
  - `models.py`: finds the latest trained model;
  - `tests/`.
- **`pyproject.toml`:**
  - jax is pinned to 0.6.2 and flax to < 0.11, because newer jax breaks tensorflow_probability, which sbx uses;
  - onnxruntime is added;
  - `[tool.uv] package = true`, so the package installs itself and scripts in subfolders can import it.

## Install

```bash
git clone git@github.com:pollen-robotics/footstepnet_envs.git && cd footstepnet_envs
git checkout microduck
uv sync                      # Python 3.12, jax with CUDA 12 (runs on CPU too, much slower)
uv run --group dev pytest    # conventions + env options, a few seconds
```

## Train

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run python train_sbx.py \
    --algo crossq --env microduck-footsteps-any-obstacle-multigoal-v0 --conf hyperparams/crossq.yml \
    -tb logs/tb --eval-freq 100000 --eval-episodes 50 --save-freq 500000
```

- **Where it goes:** runs land in `logs/crossq/microduck-footsteps-any-obstacle-multigoal-v0_<N>/`
  (`best_model.zip`, `rl_model_*_steps.zip`, `evaluations.npz`).
- **Watch it:** `uv run tensorboard --logdir logs/tb`, or the `Eval num_timesteps=…, episode_reward=…` lines in
  the output. The reward is about −1 per step, so −22 means about 22 steps to the goal.
- **When to stop:** once the eval reward stops improving, about 0.5 M steps. Stop with Ctrl-C; `best_model.zip`
  is kept.
- **Speed:** most of the cost is the 512 gradient updates every 4 env steps. On an RTX 4090 that's
  ~550–2250 steps/s, so 1 M steps takes 10–30 min. A laptop GPU runs at ~400 steps/s and a CPU at ~40.
- **Quick pipeline check:** `-n 3000 --hyperparams learning_starts:1000 n_envs:4` runs in a few seconds
  (episodes stay at the 50-step cap, because nothing is learned).
- **Other limits:** edit `OPTIONS` in `envs/microduck.py`. Give it a new env id, or a `-v1` suffix, so older runs
  stay reproducible. The limits shape the action space, so a model only runs with the limits it was trained with.

## Evaluate and watch

```bash
uv run python microduck/evaluate.py                     # newest run, 20 episodes in a window
uv run python microduck/evaluate.py logs/crossq/<run>/best_model.zip --headless --episodes 300
```

- The window shows the footsteps (older ones fainter), the goal foot as an outline, and the obstacle.
- `--zoom` sets pixels per metre (default 350; upstream uses 200 for Sigmaban), and `--pause` sets the time per step.
- `enjoy_sbx.py` also works, but doesn't print the numbers.

## Export for the robot

```bash
uv run python microduck/export_onnx.py logs/crossq/<run>/best_model.zip --out footstepnet.onnx
```

- **The graph:** the eval-mode CrossQ actor as ONNX, `obs [N,8] → step [N,3]`. The BatchRenorm layers are folded
  into the dense layers, which leaves 3 Gemm + 2 Relu + Tanh + Mul, built straight from the weights. No torch or
  OpenVINO is needed, unlike `export_sbx.py`.
- **Metadata:** the key `options` holds the limits, tolerances and foot geometry, which the robot runtime reads.
- **The script checks two things and stops if either fails:**
  - the ONNX against `model.predict` on random observations (must agree within 1e-4; typically 4e-6). jax is forced
    onto the CPU for this, because GPU jax does float32 matrix multiplies in TF32, which differ by ~4e-3;
  - `planner.py` against the gym env's own rollouts with the model: same footsteps, same number of steps, same
    outcome over 50 episodes (typically to within 2e-6).

## Use it

**On the robot:** the runtime (`pollen-robotics/microduck`, branch `footsteps`) runs the ONNX in Rust
(`duck-footstep-control`, checked step by step against `planner.py`). Turning on `[policy] footstep_control` in
`robotctl configure` fetches it from the Hub together with the tracking policy.

To publish a new planner, upload `footstepnet.onnx` to the Hub repos below. The runtime takes the limits from the
file's metadata.

**From Python:**

```python
from planner import FootstepPlanner            # microduck/planner.py
p = FootstepPlanner("footstepnet.onnx")
steps, reached = p.plan(support_pose=[0, -0.0475, 0], support_foot="right",
                        goal_pose=[0.5, 0.2, 1.0], goal_foot="left", obstacle=(0.3, 0.1, 0.05))
# steps = [(world pose [x, y, yaw], foot), ...]; the first is where the swing foot should land next
```

## The footstep contract

These conventions are shared with the tracking policy and the runtime:

- A pose is the planar `(x, y, yaw)` of a **sole centre**, 7 mm ahead of the robot's `*_foot` site, with x forward.
- **Observation** (right-support view; for a left support, negate the entries marked *):
  `[goal.x, goal.y*, cos(goal.yaw), sin(goal.yaw)*, support_is_goal_foot, obstacle.x, obstacle.y*, radius]`,
  with goal and obstacle in the support sole frame. No obstacle means radius 0.
- **Action:** a step `(dx, dy, dθ)` relative to the neutral landing pose (feet parallel, 95 mm apart). For a left
  support, negate dy and dθ. Then clip to the box and to the ellipsoid. Landing pose =
  `support ∘ (0, ±0.095, 0) ∘ step` (+ for a right support).
- **Reached:** the goal foot is within 2 cm and 5° of the goal pose.

`envs/microduck.py` mirrors microduck_rl `src/mjlab_microduck/footsteps.py`. If one changes, change the other and
retrain both the planner and the policy.

## Where everything is

| what | where |
|---|---|
| this code | `pollen-robotics/footstepnet_envs`, branch `microduck` |
| planner ONNX + its CrossQ checkpoint (private) | Hub `pollen-robotics/microduck-footstepnet` (mirror: `apirrone/microduck-footstepnet`, public) |
| planner + tracking policy + printable patterns and tag sheets (private) | Hub `pollen-robotics/microduck-footsteps` (mirror: `apirrone/microduck-footsteps`, public, which the runtime fetches today) |
| the two training runs (logs, all checkpoints) | `logs/crossq/microduck-footsteps-any-obstacle-multigoal-v0_{1,2}` (git-ignored, local; a copy on COACH in `~/footstepnet_microduck/footstepnet/logs/`; the models themselves are on the Hub) |
| tracking policy training | microduck_rl, branch `footsteps`; wandb `pollen-robotics/mjlab_microduck/m09310ur` |
| robot runtime | `pollen-robotics/microduck`, branch `footsteps` (`duck-footstep-control`, `robotd`, `robotctl`) |
| full write-up | microduck_rl `docs/footsteps_policy.md` |

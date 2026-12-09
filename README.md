# Drone Swarm 2D

Three simulated drones search a **100 × 100 m arena without waypoints**. They choose where to explore; once one detects the hidden target, all three must reach it without a collision. A shared PPO policy is the default; the runner also supports A2C, SAC and centralized control.

The previous arena was 10 × 10 m. Its waypoint-guided checkpoints are incompatible with the new observations and should be retrained. Results and timings in the experiment history describe the old task, not performance on the larger map. When reusing an old JSON config, remove `env.waypoint_frame` and `reward.search_waypoint_weight`, and check its saved map size and time limit.

Experiment history, problems, and results are in [LOG.md](LOG.md). This file describes the design.

## What does a drone see?

Each drone receives **seven distance readings**, spanning **120°** around its heading and reaching **2 m**. The first wall, circular obstacle or teammate along a ray blocks anything behind it. The reading measures how far the drone's centre can travel before its body touches that surface. These are policy inputs, not just lines painted on the replay. This is range sensing, **not an RGB camera**: a thin object between rays can be missed, and a hit does not identify what it is. Goal discovery is a separate **1.5 m proximity sensor**; it does not require the drone to face the goal.

In the evaluation GIF, the left panel is the **spectator's map**, not the policy input. The right panel shows the **actual ray readings**: one row per drone, columns from right (negative angle) through straight ahead (0°) to left (positive angle). Dark means close; full range means clear. The policy also receives motion, neighbour, wall-distance and search information (section 4.6). Stage 5 does **not** pre-mark unseen obstacles on its coverage map.

## Run a complete Stage 5 batch

**Follow-up after the first cluster batch:** 142 of the 150 learned-policy evaluations ended on an obstacle, and only one found the goal. The `stage5-vision` batch tests 19 rays over 180° instead of seven over 120°, without changing range, rewards, obstacle density, held-out layouts or the three-seed budget. Its per-run reports count whether the drone saw the impacted obstacle on the step before impact. That is not proof it had enough time to stop.

On the **wICE login node**, update the checkout and submit the two jobs:

```bash
cd /data/leuven/394/vsc39468/drone-swarm
git fetch origin
git switch extended
git pull --ff-only origin extended
mkdir -p logs

# Best held-out episode from the existing stage5 batch (no training).
sbatch --cpus-per-task=1 --time=00:30:00 cluster/train_cpu.slurm --best-replay stage5

# Three new training seeds plus an automatic, dependent best-GIF/report job.
bash cluster/submit_stage5_vision.sh
squeue -M wice -u "$USER" --array
```

After the jobs finish, check both GIFs and read the new batch results:

```bash
ls -lh runs/studies/{stage5,stage5-vision}/episode_best.gif
cat runs/studies/stage5-vision/best_episode.json
cat runs/studies/stage5-vision/comparison.md
```

Look in `runs/studies/<study>/` for `episode_best.gif`, `best_episode.json` and `comparison.md`. The renderer ranks all logged learner evaluations (not the baselines) from the completed batch: prefer success, then discovery. Among successes prefer fewer steps; among discoveries without success prefer the nearest worst drone; otherwise prefer greater search coverage. Ties use return, then layout and training seed. The winner's saved model must reproduce its logged outcome, length and return before the GIF is published. If no episode succeeded, the GIF is explicitly labelled with the actual outcome. Render only your own trusted model files.

The `stage5` study trains three independent shared PPO models from scratch (seeds **42, 43, 44**, **3,000,000 requested environment steps each**). Each gets the same 50 held-out layouts for final evaluation. The 100 × 100 m world has **300–500 randomly placed obstacle circles per layout**: Stage 5 scales the old 3–5 count per 10 × 10 m by arena **area**, not side length. It keeps the physical radii, speed and sensing range fixed. Earlier stages and the fixed-count comparison studies are unchanged. No waypoint or pretrained checkpoint is needed.

**KU Leuven wICE only.** Submit from the project directory on the cluster. `sbatch` runs training on allocated compute nodes; do **not** invoke `study.py stage5 --run` on the login node. Confirm the account in [cluster/train_cpu.slurm](cluster/train_cpu.slurm) matches your allocation, or pass `--account=YOUR_ACCOUNT` before the script name.

**First-time setup only.** Skip this block if the cluster already has a working project `.venv`.

```bash
module load Python/3.13.5-GCCcore-14.3.0
if [ ! -x .venv/bin/python ]; then python -m venv .venv; fi
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

**Submit the full batch.** One array task trains each seed. The `%2` cap allows two to run concurrently.

```bash
mkdir -p logs
sbatch --cpus-per-task=5 --time=04:00:00 --array=0-2%2 cluster/train_cpu.slurm --study stage5
squeue -M wice -u "$USER"
```

**Optional preflight instead of the full batch.** This short Slurm job exercises training, evaluation and replay on the dense map without mixing its outputs with full runs.

```bash
mkdir -p logs
sbatch --cpus-per-task=2 --time=00:20:00 cluster/train_cpu.slurm --study stage5 \
  --index 0 --output runs/preflight --set run.timesteps=128 ppo.n_envs=1 ppo.n_steps=32 \
  ppo.batch_size=32 ppo.n_epochs=1 run.eval_episodes=2 run.eval_freq=0 env.max_steps=80
```

**After all three full jobs finish**, build the comparison on wICE (no training):

```bash
module load Python/3.13.5-GCCcore-14.3.0
source .venv/bin/activate
python study.py stage5 --report
```

Resubmitting the array skips completed seeds with matching source and config; an interrupted seed starts from scratch. No earlier stage is a prerequisite.

**What to show the evaluators.** Open `runs/studies/stage5/comparison.md` first: compare **goal found**, **all drones succeeded**, **collision** and **timeout** across the three training seeds and the Random and Straight baselines. Then show `episode_first.gif` in a seed's run folder alongside `report.md` and `trajectories.png`. A failed replay is useful too: use the sensor panel to distinguish an obstacle the policy could see from one outside its view. The 2,000-step limit allows a diagonal crossing, not an exhaustive sweep. Report measured results; a successful animation alone is not evidence that the policy usually succeeds.

### University experiments

Start with `python study.py algorithms --preview`. Preview uses only the standard library, lists every condition and seed, and does not create files, train models, or submit jobs. The default algorithm study is **9 jobs**, not one: three learners times three independent training seeds. Each requests 204,800 environment steps (1,843,200 total). This is a screening budget, not evidence of convergence.

| Preset | Question |
|---|---|
| `smoke` | Do all three learners train, evaluate and produce outputs on a tiny budget? Not a performance comparison. |
| `algorithms` | PPO vs A2C vs SAC at equal interaction budgets and with the same held-out layouts. |
| `ablations` | What changes when removing exploration reward, map plus position inputs, or search formation reward, one at a time? |
| `architectures` | One policy applied separately per drone vs one network observing and acting for the whole swarm. This also changes credit assignment from per-drone to mean swarm reward. |
| `map-sizes` | Train separate models on 10, 20, 30 and 100 m arenas, then evaluate on fresh layouts of their training size. |
| `transfer` | Train only on 10 m; evaluate the **same frozen model** on fresh 10 m layouts, 20 m, 30 m, 100 m, and a 10 m world with more obstacles. |
| `stage5` | Full-budget, three-seed test on the 100 m arena at fixed obstacle density, with plots and sensor replays. |

Edit [studies.json](studies.json) to change seeds, budgets or factors. `variants` are named alternatives; `grid` takes their Cartesian product with each list of values and with seeds. Put linked changes in one variant instead of crossing them independently. `--file` accepts an alternative manifest; `--set` overrides settings for every job. `run.name` and `run.seed` are assigned by the study. For example, preview a longer pilot with `python study.py algorithms --set run.timesteps=2048000`. Supply the same overrides to the run and report commands.

On KU Leuven wICE, from the project directory with the existing cluster environment, the following are examples for when you choose to run jobs:

```bash
python study.py algorithms --preview
sbatch --cpus-per-task=5 --array=0-8%3 cluster/train_cpu.slurm --study algorithms
# After the jobs finish, with the project environment active:
python study.py algorithms --report
```

Use the indices printed by preview; `%3` caps concurrent jobs, not total credits. Confirm the account, partition and wall time in the submission script against your allocation. A study uses the manifest's worker count even on Slurm; reserve one core for the learner plus one per worker for the default subprocess backend. On an allocated compute node, `python study.py algorithms --run` runs the whole grid sequentially. Resubmitting skips completed jobs with matching config and source; failed or interrupted jobs restart from scratch. Do not intentionally submit the same index twice concurrently.

Results go to `runs/studies/<preset>/`: `comparison.csv` includes seed IDs, configuration IDs, success, collisions, timeouts, final distance, returns, actual steps and training seconds; `comparison.md` and `comparison.png` summarize outcomes. `--report` includes only completed jobs matching the current manifest and source; it prints how many are missing. Historical single-run folders remain readable with `python compare_runs.py --md`.

**Interpreting results:** Compare held-out success and collisions, not just return: changing the reward changes its numerical scale. Evaluation episodes test layouts; independent training seeds test learning variability. The table shows sample SD across training seeds, not a confidence interval. Three seeds are useful for screening; confirm conclusions on fresh training and layout seeds after tuning. Equal steps need not mean equal compute: SAC reuses replay data, while PPO and A2C use rollouts. Record actual steps (rollouts can overshoot), time and hardware. Keep shared settings fixed in a first pass; for a tuned comparison give each learner the same tuning budget. By default study jobs skip GIFs, per-run plots and periodic evaluation; enable them on selected runs.

The map-size comparisons keep sensor range, physical cell size, time limit and obstacle **count** fixed; density falls with area. With the default `env.map_bins=10`, each input region reports the fraction of native cells searched. Use `env.map_bins=0` for a native-resolution input instead (this changes the network shape). Shared controls use one row and one reward per drone; centralized controls use one joint observation/action and the mean swarm reward. Both budgets count **environment** steps. The existing `ppo.n_envs`, `ppo.net_arch`, `ppo.gamma`, `ppo.normalize_reward`, `ppo.lr_schedule` and `ppo.device` settings apply to all learners; algorithm-specific settings live under `ppo`, `a2c` and `sac`. SAC replay capacity counts agent samples, while `sac.learning_starts` counts environment transitions.

Regression coverage lives in [test_experiments.py](test_experiments.py), including save/reload and prediction for every algorithm and architecture. The intended check in a configured environment is `python -m unittest -v test_experiments`.

## 1. Research question

How do reward design and coordinated control affect the balance between mission completion, formation maintenance, and hazard avoidance in a small drone swarm?

## 2. Architecture

```mermaid
flowchart TD
    CFG["config.py: parameters, stages, validation"] --> ENV["environment.py: DroneSwarm2D"]
   CFG --> TR["training.py: PPO / A2C / SAC, callbacks, periodic evaluation"]
    ENV --> VEC["swarm_vec_env.py: one row per drone"]
    VEC --> TR
    ENV --> DIAG["diagnostics.py: baselines, metrics, plots, report"]
    TR --> RUN["run_experiment.py: entry point"]
    DIAG --> RUN
    RUN --> OUT["runs/timestamp_name/"]
    OUT --> CMP["compare_runs.py: compare runs and seeds"]
```

Run the examples from the folder containing this README.

## 3. Source files

| File | Responsibility |
|---|---|
| `config.py` | All tunable parameters, curriculum stages, CLI overrides, validation |
| `environment.py` | `DroneSwarm2D`: dynamics, observation, rays, search, rewards, collisions, success |
| `swarm_vec_env.py` | Exposes each drone as its own row so one shared policy trains on all drones |
| `training.py` | Learner construction, vectorised environments, training monitor, periodic evaluation |
| `diagnostics.py` | Random and straight-line baselines, learned-policy evaluation, metrics, plots, GIFs, diagnosis, report |
| `run_experiment.py` | Entry point: configure, train, evaluate, save artifacts into a timestamped run folder |
| `compare_runs.py` | Groups distinct seeds with matching settings and provenance; exports comparisons |
| `study.py`, `studies.json` | Preview, execute, resume and report named experimental designs |
| `requirements.txt` | Python dependencies |
| `cluster/setup_gpu_venv.sh` | Builds `.venv-gpu` with a CUDA build of torch |
| `cluster/train_cpu.slurm` | Slurm batch job for one training run on CPU cores (recommended) |
| `cluster/progress.py` | Shows how far a running training is |
| `cluster/train_gpu.slurm` | Slurm batch job for one training run on a GPU node |

## 4. Environment

### 4.1 World and drones

| Property | Value |
|---|---|
| Arena | Square, 100 × 100 m; walls at 0 and 100 |
| Drones | 3 per swarm, radius 0.15 m |
| Drone-drone collision | Centre distance below 0.30 m |
| Time step | 0.1 s |
| Speed and acceleration | Maximum 1.0 m/s and 1.0 m/s² |
| Episode limit | 2,000 steps (200 simulated seconds): enough to cross the diagonal, not to sweep the whole arena |
| Start | Drones evenly spaced on a circle of radius `start_spread` (0.5 m) around the swarm centre |

Each step the acceleration updates velocity, velocity is clipped to the maximum speed, and position is updated. This is a simple kinematic model.

### 4.2 Actions

The action is a `(3, 2)` array in $[-1, 1]$: one two-component acceleration per drone, scaled by `max_accel`. During search, actions and observed vectors use world axes. The environment does not pick the next cell or steer the swarm. At detection, each drone switches to its own frame with $+x$ pointing toward the target; that frame stays fixed for the rest of the episode.

An optional coupling blends each drone's action toward the swarm mean: $a_i' = \bar{a} + \alpha (a_i - \bar{a})$, where $\alpha$ is `env.action_residual_scale`. The default $\alpha = 1$ gives independent actions.

### 4.3 Target and search

- In the full task the target is hidden and randomised each episode.
- A drone detects the target within `target_sense_range` (1.5 m). Once any drone detects it, the whole swarm knows its position.
- Coverage and exploration reward use 100 × 100 cells of 1 m. A cell counts as searched when its centre is within about 0.79 m of a drone: sensing range minus half a cell diagonal, so a fully searched map guarantees detection.
- Cells outside the random target area (`env.skip_targetless_cells`) and cells known to be excluded by a random obstacle (`env.skip_obstacle_cells`) start marked and give no exploration reward.
- Before detection each drone sees its position and a shared 10 × 10 summary of coverage. It gets credit for newly covered cells, not for heading in a prescribed direction.
- Stages 1 and 2 set `env.target_known_at_reset=true`: they test approach without depending on the arena size. Stage 1 retains the short fixed route as a navigation warm-up.

### 4.4 Obstacles and walls

- The plain config uses 3–5 random obstacles; `--stage 5_full` scales that count with area (300–500 at 100 m). Radii stay at 0.5–0.9 m and the start drones and target have clearance. Placement allows overlapping circles; counts refer to circles, not distinct connected obstacles.
- Touching an obstacle, a wall, or another drone ends the episode as a collision.
- Stage presets 1 to 3 disable obstacles; Stage 4 uses 1 to 2. Walls are always active.

### 4.5 Success and termination

- Success: every drone is within `success_radius` (0.8 m) of the target on the same step, with no collision.
- An episode terminates on success or any collision. It is truncated at `max_steps`.
- Outcome labels: `success`, `obstacle`, `boundary`, `drone_collision`, `timeout`.

### 4.6 Vision and observation

Each drone has 7 rays spanning 120°, reaching 2.0 m, pointing along its velocity direction. A ray reports the nearest obstacle, wall, or drone, without identifying which.

`env.rays_see_drones=false` makes the rays ignore other drones. In formation flight about 86% of ray hits are teammates, so the switch was tested in Stage 4. Obstacle crashes fell (4 and 7 against 9 and 10 per 100 episodes), but drone collisions rose (10 and 31 against 1 and 4) and success fell (86% and 61% against 90% and 84%): the rays are also the policy's close-range sensor for its neighbours. The default stays `true` (LOG 2026-11-14.22).

Each drone receives one observation row. By default the row has **124 values**; in general $13 + 2(n-1) + \text{rays} + \text{observed map width}^2$.

| Block | Size | Content |
|---|---|---|
| Velocity | 2 | Normalised by maximum speed, in the frame of section 4.2 |
| Target vector | 2 | Zero until found; scaled by world size |
| Other drones | 4 | Relative positions, nearest first, clipped to ±3 m and divided by 3 |
| Heading | 2 | cos and sin relative to the frame |
| Rays | 7 | Normalised by `vision_range`; 1.0 means nothing in range |
| Wall distances | 4 | Along the frame's +x, −x, +y, −y, divided by `vision_range` |
| Found flag | 1 | 1 once the target is found |
| Own position | 2 | Scaled to [−1, 1]; zero once found |
| Searched map | 100 | Fraction of native cells marked in each region; zero once found |

The policy is a feed-forward network without memory. Obstacles outside the rays are forgotten; the searched map is the only record of past search.

`env.observe_search_map=false` replaces own position and the searched map with zeros. It is an ablation switch: hiding the map raised the found rate and lowered the success rate (LOG 2026-11-14.11).

## 5. Reward

Each term is computed per drone per step. The environment reports the mean over drones; training gives each drone its own reward.

| Term | What it measures | Default weight | Active |
|---|---|---|---|
| `progress` | Mean decrease in distance to the target | 2.0 | After detection |
| `exploration` | Newly searched cells, credit shared between drones | 2.0 | Before detection |
| `target_found` | One-time bonus on first detection | 70.0 | At detection |
| `cohesion` | Distance beyond the cohesion radius (1.0 m in both phases; `search_cohesion_radius` sets the value before detection) | 0.5 | Always |
| `formation` | Mean error of pairwise distances against the initial triangle | 0.75 (`search_formation_weight` before detection, `formation_weight` after) | Always |
| `separation` | Surface gap below 0.3 m | 1.0 | Always |
| `obstacle_proximity` | Clearance below 1.0 m | 1.0 | Always |
| `wall_proximity` | Clearance below 1.0 m from walls | 3.0 | Always |
| `step` | Constant cost per step | 0.01 | Always |
| `collision` | One-time penalty | 10.0 | On collision |
| `success` | One-time bonus | 50.0 | On success |

Formation and cohesion are shaped in both phases, so the swarm has an incentive to stay grouped even before detection. Exploration is paid once per newly searched native cell; several drones reaching the same cell on the same step split the credit.

Current behaviour: the collision penalty applies to every drone, not only the one that crashed. See [LOG.md](LOG.md) for open items.

## 6. Learning setup

Defaults from `config.py`:

| Parameter | Default |
|---|---|
| Learning rate | 3e-4 |
| Learning-rate schedule (`ppo.lr_schedule`) | `constant`; stages 3 to 5 set `linear` (falls to 0 over the run) |
| Environments | 4 (separate processes when above 1) |
| Steps per environment per update | 512 |
| Minibatch (`ppo.batch_size`) | 768 drone samples, so 80 gradient steps per update (192 and 320 until 2026-11-15) |
| Epochs | 10 |
| Discount, GAE lambda, clip range | 0.99, 0.95, 0.2 |
| Entropy coefficient | 0.005 |
| Initial log std | −1.0 |
| Network | MLP, hidden sizes [64, 64] |
| Reward normalisation | On during training; reported returns are raw |
| Device (`ppo.device`) | `auto` (GPU if visible, otherwise CPU); set `cpu` or `cuda` explicitly when benchmarking |

One update holds `n_steps × n_envs × num_drones` samples: 2,048 environment steps and 6,144 samples by default. `run.timesteps` counts environment steps, and SB3 counts one timestep per drone row.

**Gradient steps per update: 80, not 320.** Each update makes 10 passes (epochs) over its 6,144 samples, in minibatches of `ppo.batch_size`. With 768 that is 8 minibatches per epoch, so **80 gradient steps per update**. Until 2026-11-15 the minibatch was 192: 32 per epoch, 320 gradient steps.

- Why it changed: each gradient step has a fixed Python and PyTorch overhead that dominates the tiny [64, 64] network, so the update took about 0.83 s and was the floor of the training time. With 768 it takes about 0.28 s ([PPO_inner_workings.md](PPO_inner_workings.md)).
- Effect: a 2M-step run trains in 10 to 22 minutes instead of 19 to 26, at about 40% fewer credits. All three Stage 3 and all three Stage 4 seeds still pass the gate (LOG 2026-11-15.4). Stage 3 is unchanged (mean 93% against 94%); Stage 4 is a few points lower (mean 85% against 89%, within the noise of 100 episodes).
- A smaller minibatch (`--set ppo.batch_size=192`) gave slightly higher scores on the historical 10 m Stage 4. This has not been established for the new Stage 5; do not use old timings to estimate its runtime.

Keep `n_envs × n_steps` at 2,048. With 1,024 an update holds about five Stage 3 episodes, and the result depended on the training seed: 33% to 88% (LOG 2026-11-14.12 and 2026-11-14.13).

These defaults differ from the reference Stage 1 runs documented in [LOG.md](LOG.md).

## 7. Curriculum

Stages are presets in `config.STAGES`. Each stage trains from scratch; there is no warm start.

| Stage | Tests | Target | Obstacles | Budget |
|---|---|---|---|---|
| `1_known_fixed` | Navigation and coordination in a fixed layout | Known, fixed | None | 300k |
| `2_known_random` | Random start and target | Known | None | 500k |
| `3_search` | Exploration with a hidden target | Hidden | None | 2M |
| `4_search_few_obstacles` | Search with 1 to 2 obstacles | Hidden | 1 to 2 | 2M |
| `5_full` | Hidden-goal search at fixed obstacle density | Hidden | 300–500 at 100 m | 3M |

Stages 3 to 5 also set `ppo.lr_schedule=linear`.

Move to the next stage only after reliable performance across several training seeds. The proposed gate is about 80% success across at least three seeds.

Historical results on the **old 10 m task only** (details in [LOG.md](LOG.md), entries 2026-11-14.8 to 2026-11-15.5):

| Stage | Status |
|---|---|
| `1_known_fixed` | 100% on one seed (2026-11-05); not re-run since |
| `2_known_random` | 100% on two seeds on 2026-11-05. On the current code two of three seeds fail (37% to 98%). Open issue, LOG 2026-11-14.15. |
| `3_search` | 94%, 93% and 95% on three seeds at 2M steps with 320 gradient steps per update; 94%, 91% and 93% with the current 80. Passes the gate. |
| `4_search_few_obstacles` | 90%, 84% and 93% on three seeds at 2M steps with 320 gradient steps per update (Greedy 92% to 93%); 84%, 87% and 83% with the current 80. Passes the gate. |
| `5_full` | Not run with the current settings |

## 8. Running

Run from the code folder with the project virtual environment active. On the VSC, run real training as batch jobs; see sections 10.2 to 10.4.

```bash
python run_experiment.py --list-params
python run_experiment.py --stage 1_known_fixed --timesteps 2000 --episodes 3 --no-gif --name smoke
python run_experiment.py --stage 3_search --name search --seed 42 \
  --hypothesis "Hidden-target search with a stricter searched map" \
  --set reward.formation_weight=0.5
python compare_runs.py --last 3 --md
```

Precedence, lowest to highest: `config.py` defaults, `--config` JSON file, `--stage`, `--timesteps`/`--seed`/`--name`/`--episodes`/`--hypothesis`, `--set section.name=value`.

Values for `--set` are JSON-like: use `true`/`false` for booleans and unquoted numbers.

## 9. Run outputs

Each run creates `runs/<timestamp>_<name>/`:

| File | Content |
|---|---|
| `report.md` | Summary, outcomes, crashes by phase (search or approach), reward breakdown, automatic diagnosis (read first) |
| `results.json` | Machine-readable summaries, confidence intervals, diagnosis |
| `config.json` | Authoritative parameters used in the run |
| `metadata.json` | Status, git commit, Python version, command |
| `model.zip` | Final PPO model |
| `training_episodes.csv` | One row per training episode, with `r_*` reward terms |
| `eval_curve.csv` | Periodic evaluation during training |
| `episode_metrics_ppo.csv`, `episode_metrics_baselines.csv` | Per-episode evaluation metrics |
| `trajectories.png`, `reward_breakdown.png`, `training_curves.png` | Plots. With random obstacles, `trajectories.png` has one panel per episode (rows = policies, columns = the first 4 evaluation episodes, the same layout per column), each with that episode's own obstacles and target. Without them, it overlays 12 episodes per policy. |
| `episode_first.gif`, `episode_failure.gif` | Replays of the learned policy showing drones at true size, their rays, coverage and the target (faint until found). Long episodes are sampled for display. Disable with `--no-gif`. |
| `sb3_log/` | SB3 logs |

Evaluation uses identical layout seeds for Random, Straight, and the learned policy. Straight flies east until detection and then moves the swarm centroid toward the detected target. It does not consult the searched map or avoid obstacles.

## 10. Setup

- Install the packages in `requirements.txt` into a project virtual environment.
- Activate the environment and confirm `which python` and `$VIRTUAL_ENV` point to it before installing anything.
- Confirm imports for `torch`, `stable_baselines3`, `gymnasium`, and `matplotlib`.
- Cluster-specific setup is recorded in [LOG.md](LOG.md) and in sections 10.1 to 10.5.

### 10.1 Two virtual environments

| Venv | torch build | Use on |
|---|---|---|
| `.venv` | `2.15.0+cpu` (no CUDA) | Any CPU session or CPU batch job. The default choice. |
| `.venv-gpu` | `2.15.0+cu132` (bundles its own CUDA 13.2 runtime) | GPU nodes with A100, H100, B200 or RTX 5000 Ada cards. Not P100/V100: CUDA 13 does not support them. |

Both use the `Python/3.13.5-GCCcore-14.3.0` module and the same package versions; only the torch build differs. `.venv-gpu` is built by `bash cluster/setup_gpu_venv.sh`, which needs no GPU and no CUDA module. In `.venv`, use `python -m pip`: its `pip` launcher is broken (LOG 2026-11-14.1).

Which device the PPO network uses is set by `ppo.device` (`auto`, `cpu`, `cuda`). Each run records its host, Slurm job, venv, torch build and GPU name in `metadata.json` under `hardware`.

### 10.2 Interactive session or batch job

Training can run in two places. Both write to the same `runs/` folder.

| | Interactive session | Batch job (`sbatch`) |
|---|---|---|
| What it is | A shell on a compute node that you type into | A script queued by Slurm; it runs on its own node without a terminal |
| CPU cores | 2 (limit of the `interactive` partition on wICE) | 9 by default (`cluster/train_cpu.slurm`); 17 recommended for Stage 4 and later (`--cpus-per-task=17`); up to 72 on a `batch` node |
| Parallel environments | `ppo.n_envs` 4 by default, which overloads the 2 cores | `ppo.n_envs = cores - 1` (8 with 9 cores, 16 with 17) |
| Measured training speed (Stage 3, minibatch 192) | about 800 environment steps/s | about 1,560 environment steps/s (9 cores) |
| Stage 3 preset (2M steps), whole job, minibatch 768 | not measured | 14 to 23 min, 310 to 500 credits (9 cores) |
| Stage 4 preset (2M steps), whole job, minibatch 768 | not measured | 11 to 14 min, 470 to 590 credits (17 cores) |
| Ends when | You close the terminal or the session times out | The job finishes, independent of your terminal |
| Use for | Editing code, smoke tests (`--timesteps 2000`), reading reports | Every real experiment, and several seeds at once |

**Why batch jobs were introduced.** The interactive session gives only 2 cores. Training time is spent mostly in simulating the drones, and each parallel environment (`ppo.n_envs`) is a separate process that needs its own core. A batch job can request more cores, so more environments step in parallel. With 9 cores, training runs about twice as fast as in the interactive session. Several jobs can also run at the same time, one per training seed.

**How they were added.**

| File | Role |
|---|---|
| `cluster/train_cpu.slurm` | New. Batch job on the wICE `batch` partition: 9 cores, 4 h limit, account `lp_deeplearning_gt_2026b`, `.venv`, `ppo.device=cpu`. Passes all its arguments to `run_experiment.py`. |
| `cluster/train_gpu.slurm` | New. The same for one A100 GPU (`gpu_a100` partition), with `.venv-gpu` and `ppo.device=cuda`. |
| `cluster/progress.py` | New. Prints how far a running training is (section 10.4). |
| `config.py`, `training.py` | New option `ppo.device`, used to choose CPU or GPU. |

`cluster/train_cpu.slurm` sets `ppo.n_envs` to the number of cores minus one; the remaining core runs PPO itself. It also sets `ppo.n_steps = 2048 / n_envs` (256 with 9 cores), so each PPO update still holds 2,048 environment steps, as with the defaults (4 × 512). More cores then make training faster without changing the amount of data per update. Until 2026-11-14 the script used 1,024 steps per update, which made Stage 3 depend on the training seed (LOG 2026-11-14.13). Any `--set` you pass overrides these values. The job also runs Python unbuffered (`python -u`), so its log file shows progress lines as they happen.

**Interactive run.** From the project folder in the interactive terminal:

```bash
cd /data/leuven/394/vsc39468/drone-swarm
source .venv/bin/activate
python run_experiment.py --stage 3_search --timesteps 2000 --episodes 3 --no-gif --name smoke --set ppo.n_envs=2
```

Use `ppo.n_envs=1` or `2` here so the processes do not exceed the 2 cores. Use the interactive session only for such smoke tests; real training runs as a batch job (section 10.3).

### 10.3 Running a batch job (recommended for training)

Every real training run goes through `sbatch cluster/train_cpu.slurm`, not through `python run_experiment.py` in the interactive terminal. You do not activate a venv or start Python yourself: the script loads the Python module, activates `.venv`, sets `ppo.device=cpu`, `ppo.n_envs` and `ppo.n_steps` from the core count, and calls `run_experiment.py`.

Step by step:

1. Open any terminal on the VSC (the interactive session is fine) and go to the project folder:

   ```bash
   cd /data/leuven/394/vsc39468/drone-swarm
   ```

2. Submit. Options for Slurm (`--cpus-per-task`, `--time`) go **before** the script name; everything **after** it goes to `run_experiment.py` (`--stage`, `--name`, `--seed`, `--episodes`, `--no-gif`, `--set ...`).

   ```bash
   # Stage 3: 9 cores (the script default)
   sbatch --time=00:50:00 cluster/train_cpu.slurm --stage 3_search --name search --seed 43 --episodes 100 --no-gif

   # Stage 4: 17 cores
   sbatch --cpus-per-task=17 --time=00:50:00 cluster/train_cpu.slurm \
          --stage 4_search_few_obstacles --name s4 --seed 42 --episodes 100
   ```

   Leave out `--no-gif` to record the first episode and, if different, the first failure. `sbatch` prints the job ID; console output goes to `logs/slurm-<jobid>.out`.

3. Three seeds at once, one job each. Runs that share a `--name` are grouped as seeds by `compare_runs.py`:

   ```bash
   for s in 42 43 44; do
        sbatch --cpus-per-task=17 --time=00:50:00 \
           cluster/train_cpu.slurm --stage 4_search_few_obstacles --name s4 --seed $s --episodes 100
   done
   ```

4. Follow the jobs (section 10.4), then read `runs/<timestamp>_<name>/report.md`. Compare seeds with `python compare_runs.py --last 3 --md` (with `.venv` active).

5. To use 320 gradient steps per update instead of the default 80 (section 6), add `--set ppo.batch_size=192` after the script name.

Run folders include a unique suffix, so jobs with the same name can start together.

Options for `sbatch` go before the script name, for example `sbatch --cpus-per-task=17 --time=08:00:00 cluster/train_cpu.slurm ...`; `ppo.n_envs` and `ppo.n_steps` follow the core count automatically. `sbatch --test-only cluster/train_cpu.slurm ...` shows the estimated start time without submitting.

More cores give diminishing returns. The PPO gradient update runs in one process whatever the core count (about 1 s per update with minibatch 192, about 0.3 s with 768); only the environment stepping is parallel. Stage 4, 200k-step benchmark with minibatch 192 (LOG 2026-11-14.23):

| Cores | `n_envs` × `n_steps` | Environment steps/s | 2M steps of training | Core-minutes for 2M steps |
|---|---|---|---|---|
| 9 | 8 × 256 | 1,287 | about 26 min | about 234 |
| 17 | 16 × 128 | 1,606 | about 21 min | about 357 |
| 33 | 32 × 64 | 1,911 | about 17.5 min | about 577 |

The Stage 4 runs used `--cpus-per-task=17`: 25% faster than 9 cores for about 1.5 times the credits. 33 cores costs 2.5 times the credits for 1.5 times the speed, and its 64-step rollout segments are untested. The script default stays at 9.

The jobs use only about 20% of the cores they reserve (`seff <jobid>`). Each environment step costs under 1 ms; the environment processes then wait for the main process, which gathers the observations, runs the network and sends the actions back. With minibatch 768 this per-step work in the main process is the bottleneck, so more cores would not make runs faster (LOG 2026-11-15.4).

Each single run writes results to `runs/<timestamp>_<name>/` and study jobs write under `runs/studies/<preset>/`. Each job writes its console output to `logs/slurm-<jobid>.out`.

### 10.4 Tracking progress

Check whether the job is queued (`PD`) or running (`R`):

```bash
squeue -M wice -u $USER
```

See how far the training is:

```bash
python3 cluster/progress.py              # newest run in runs/
python3 cluster/progress.py runs/<folder> # a specific run
watch -n 30 python3 cluster/progress.py  # refreshes every 30 s, Ctrl+C to stop
```

Example output:

```text
20261114_190757_search  [running]
  progress  703,488/1,000,000 env steps (70.3%)
  time      7.5 min elapsed, ~3.2 min left in training (evaluation and report follow)
  training  success 44% in the last rollout
  eval      success 50% at the latest periodic evaluation
```

The helper reads the SB3 progress CSV and converts sample counts to environment steps for shared or centralized policies. It uses only the standard library and also discovers study runs. The full console output can be followed with `tail -f logs/slurm-<jobid>.out`. A job is cancelled with `scancel -M wice <jobid>`.

### 10.5 GPU training (optional)

For this project, CPU batch jobs are faster than GPU training. The policy is a small MLP ([64, 64]) and most of the time goes to simulating the drones, which always runs on the CPU. On the GPU, each step adds a transfer to and from the card, and the work per step is too small to make up for it. In a 50,000-step benchmark the GPU run trained at 627 environment steps/s against 796 on CPU (LOG 2026-11-14.5). A GPU becomes worthwhile only with much larger networks or a batched GPU environment.

To try it anyway, open an interactive GPU session on the `mindwell` cluster from the CPU terminal. The `env -u ...` part removes the Slurm variables of the current CPU session; otherwise `srun` would try to run inside that session instead of requesting a new one.

```bash
env -u SLURM_JOB_ID -u SLURM_JOBID -u SLURM_STEP_ID -u SLURM_STEPID -u SLURM_NTASKS -u SLURM_NNODES \
    -u SLURM_JOB_NODELIST -u SLURM_JOB_PARTITION -u SLURM_CLUSTER_NAME -u SLURM_CLUSTERS \
    srun --clusters=mindwell --partition=interactive --account=lp_deeplearning_gt_2026b \
    --nodes=1 --ntasks=1 --cpus-per-task=1 --gpus-per-node=1 --time=02:00:00 --pty /bin/bash -l
export TERM=xterm-256color
```

`export TERM=xterm-256color` makes the new shell's terminal display and keys work correctly. This session has one NVIDIA RTX 5000 Ada GPU and, as written, 1 CPU core. Raise `--cpus-per-task` (for example to 4) or set `ppo.n_envs=1`, otherwise the environment processes compete for one core.

In the GPU shell:

```bash
cd /data/leuven/394/vsc39468/drone-swarm
module load Python/3.13.5-GCCcore-14.3.0
source .venv-gpu/bin/activate
export XDG_CACHE_HOME=$VSC_SCRATCH/.cache MPLCONFIGDIR=$VSC_SCRATCH/.cache/matplotlib
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python run_experiment.py --stage 3_search --name search_gpu --seed 42 --no-gif --set ppo.device=cuda
```

The check should print `2.15.0+cu132 True NVIDIA ...`. The `export` line avoids matplotlib cache warnings: the GPU session has no writable `$HOME/.cache`.

As a batch job on a wICE A100 instead: `sbatch cluster/train_gpu.slurm --stage 3_search --name search_gpu --seed 42 --no-gif`. A100 jobs can wait many hours in the queue.

## 11. Known limitations

- Success rates from the previous 10 m task do not establish performance on 100 m. Use several training seeds and compare discovery, success and collisions on held-out layouts. The larger area makes discovery harder even for a policy that avoids collisions.
- Rays do not report what they hit. Keeping other drones in the rays is supported by experiment (section 4.6); labelling each hit as drone or obstacle/wall is an untested idea for Stage 5.
- No mid-training checkpoints: study resume skips completed jobs but restarts interrupted ones.
- The policy has no memory beyond the searched map.
- The collision penalty applies to all drones; see [LOG.md](LOG.md).

## 12. Glossary

- **Episode:** one run from reset to success, collision, or time limit.
- **Return:** sum of reward over an episode. It is not a substitute for success rate.
- **Policy:** the neural network that maps observations to actions.
- **PPO:** a clipped policy-gradient algorithm.
- **Terminated vs truncated:** terminated means success or collision; truncated means the time limit was reached.
- **Deterministic evaluation:** the policy uses its mean action with no sampling noise.
- **Searched map:** a grid of cells marked once a drone has covered them. Cells that cannot contain the target start as marked.
- **Frame:** the axes used for observed vectors and actions: world axes during search, then per-drone axes fixed at detection. See section 4.2.
- **Found rate:** share of episodes in which the target is detected.
- **Conversion:** share of the episodes with the target found that end in success.

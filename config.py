"""Single place for every tunable value.

Edit the defaults below, or leave them alone and override per run:
  python run_experiment.py --stage 1_known_fixed            # preset from STAGES at the bottom of this file
  python run_experiment.py --set reward.collision_penalty=20 ppo.learning_rate=1e-4
  python run_experiment.py --list-params                    # every parameter and its default
Order of precedence: defaults < --config file < --stage < --timesteps/--seed/... < --set.
"""
from __future__ import annotations

import json
import math
import hashlib
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class EnvConfig:
    # --- world and physics (units: metres, seconds) ---
    world_size: float = 10.0           # square arena, walls at 0 and world_size
    drone_radius: float = 0.15         # two drones collide when centres are closer than 2 * drone_radius
    dt: float = 0.1                    # seconds per step
    max_speed: float = 1.0
    max_accel: float = 1.0
    action_residual_scale: float = 1.0
    max_steps: int = 800               # episode time limit (steps); searching needs far more than flying to a known target
    num_drones: int = 3

    # --- start and target ---
    random_start: bool = True          # swarm centre drawn uniformly from [edge_margin, world_size - edge_margin]^2
    random_target: bool = True         # same for the target
    edge_margin: float = 1.0           # keeps random starts/targets away from the walls
    min_start_target_distance: float = 5.0  # resample until start centre and target are at least this far apart
    start_center: list = field(default_factory=lambda: [1.5, 1.5])  # used only if random_start=false
    start_jitter: float = 0.3          # random shift of start_center, +- per axis (random_start=false only)
    target: list = field(default_factory=lambda: [8.5, 8.5])  # used only if random_target=false
    start_spread: float = 0.5          # drones start evenly spaced on a circle of this radius around the start centre
    success_radius: float = 0.8        # success = every drone within this distance of the target
    cohesion_radius: float = 1.0       # max distance from the swarm centroid before the cohesion penalty applies
    search_cohesion_radius: float = 1.0  # same limit while the target is still hidden; above cohesion_radius lets the swarm spread out to search

    # --- target search (the target is hidden from the policy until found) ---
    target_sense_range: float = 1.5    # a drone detects the target, and marks map cells searched, within this distance
    explore_cell: float = 1.0          # cell size of the searched map: (world_size / cell)^2 values in the observation
    map_bins: int = 0                  # 0: native grid; otherwise pool searched fractions into map_bins x map_bins
    skip_targetless_cells: bool = True  # cells that cannot contain a random target (outside edge_margin) start as searched: no reward, never a waypoint
    waypoint_frame: bool = True        # while searching, the drones share a frame whose +x always points from the swarm centroid to the search waypoint; false = world axes
    observe_search_map: bool = True    # false hides the searched map and own position from the policy (zeros), leaving the waypoint as the only search guidance
    skip_obstacle_cells: bool = True   # cells that random obstacles keep free of the target (obstacle_safe_margin) start as searched: never a waypoint inside or beside an obstacle

    # --- obstacle vision (rays point along each drone's velocity) ---
    num_rays: int = 7
    vision_angle: float = 120.0        # degrees covered by the rays
    vision_range: float = 2.0          # metres; stopping distance at max_speed is max_speed^2 / (2 * max_accel)
    rays_see_drones: bool = True       # false: rays report only walls and obstacles (other drones are already in the observation as relative positions)

    # --- obstacles ---
    random_obstacles: bool = True      # new random obstacles every episode; false = use the fixed list below
    min_obstacles: int = 3             # set min=max=0 for an obstacle-free world
    max_obstacles: int = 5
    min_obstacle_radius: float = 0.5
    max_obstacle_radius: float = 0.9
    obstacle_safe_margin: float = 0.6  # random obstacles keep this much free space around the start drones and the target
    obstacles: list = field(default_factory=lambda: [[3.0, 3.0, 0.7], [5.0, 5.5, 0.9], [7.0, 3.5, 0.6]])  # [x, y, radius]; random_obstacles=false only


@dataclass
class RewardConfig:
    # Per-step terms; the success/collision terms are paid once because the episode ends.
    target_found_bonus: float = 70.0   # + once, on first detection; above the exploration a full map can yield (about 67)
    search_waypoint_weight: float = 2.0   # + weight * decrease in the drone's own distance to the search waypoint (only until found); same scale as progress_weight
    search_formation_weight: float = 0.75  # - weight * formation error per step while searching; 0 lets the swarm break formation before detection

    wall_weight: float = 3.0
    wall_margin: float = 1.0
    progress_weight: float = 2.0       # + weight * mean decrease in distance to the target per step (only once found)
    explore_weight: float = 2.0        # + weight per map cell searched for the first time (only until the target is found)
    cohesion_weight: float = 0.5       # - weight * mean(max(0, distance to centroid - env.cohesion_radius)) per step
    formation_weight: float = 0.75     # - weight * formation error per step; applied only once the target is found
    separation_weight: float = 1.0     # - weight * mean(max(0, margin - gap to nearest drone) / margin) per step
    separation_margin: float = 0.3     # gap (m, surface to surface) below which drones are penalised; 0 disables
    obstacle_weight: float = 1.0       # - weight * mean(max(0, margin - clearance) / margin) per step
    obstacle_margin: float = 1.0       # m; shaping distance, keep <= env.vision_range (the policy cannot see farther)
    step_penalty: float = 0.01         # - constant per step (pushes for speed)
    collision_penalty: float = 10.0    # - once; the episode ends on any collision (obstacle, wall, drone)
    success_bonus: float = 50.0        # + once; the episode ends on success


@dataclass
class PPOConfig:
    learning_rate: float = 3e-4
    lr_schedule: str = "constant"      # "constant", or "linear": learning_rate falls linearly to 0 over the run, which settles the policy late in training
    n_envs: int = 4                    # parallel environments (separate processes if > 1); n_steps below is per environment
    n_steps: int = 512                 # rollout length per environment per update; n_envs * n_steps = environment steps per update (keep 2048: 1024 holds too few episodes per update and made Stage 3 seed-dependent)
    batch_size: int = 768              # minibatch of drone samples; one update holds n_steps * n_envs * num_drones samples (6144 by default), so 768 gives 8 minibatches per epoch and 80 gradient steps per update (192 gave 320)
    n_epochs: int = 10
    gamma: float = 0.99                # discount; 0.99 looks ~100 steps (10 s) ahead
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.005            # raise (e.g. 0.005) if the policy stops exploring too early
    log_std_init: float = -1.0         # initial action noise = exp(value); SB3 default 0 (std 1.0) drowns a [-1, 1] action range
    net_arch: list = field(default_factory=lambda: [64, 64])  # hidden layer sizes; try [128, 128] for the larger observation
    normalize_reward: bool = True      # divide rewards by a running std during training only; reported returns stay raw
    device: str = "auto"               # torch device for the network: "auto" (GPU if visible), "cpu", "cuda", "cuda:1"; env simulation always runs on CPU


@dataclass
class A2CConfig:
    learning_rate: float = 7e-4
    n_steps: int = 5
    gae_lambda: float = 1.0
    ent_coef: float = 0.0


@dataclass
class SACConfig:
    learning_rate: float = 3e-4
    buffer_size: int = 100_000
    learning_starts: int = 1_000     # environment transitions, not individual drone rows
    batch_size: int = 256
    train_freq: int = 1              # vector steps between updates
    gradient_steps: int = 1
    tau: float = 0.005


@dataclass
class RunConfig:
    name: str = "baseline"             # run folder suffix; runs with the same name are grouped as seeds by compare_runs.py
    hypothesis: str = ""               # one sentence: what do you expect this run to show? goes in the report
    seed: int = 42
    timesteps: int = 100_000           # total training steps in environment steps (each step gives one sample per drone)
    eval_episodes: int = 30            # final evaluation episodes (same seeds for every policy)
    eval_freq: int = 50_000            # periodic evaluation during training; 0 disables
    periodic_eval_episodes: int = 10
    gif: bool = True
    algorithm: str = "PPO"
    architecture: str = "shared"
    eval_seed: int = -1               # -1 preserves the historical seed + 1000 convention
    eval_scenarios: dict = field(default_factory=dict)
    plots: bool = True


@dataclass
class Config:
    env: EnvConfig = field(default_factory=EnvConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    run: RunConfig = field(default_factory=RunConfig)
    a2c: A2CConfig = field(default_factory=A2CConfig)
    sac: SACConfig = field(default_factory=SACConfig)

    @property
    def rows_per_swarm(self):
        return self.env.num_drones if self.run.architecture == "shared" else 1

    def to_dict(self) -> dict:
        return asdict(self)


# Curriculum presets for --stage. Each is a set of overrides on the defaults above.
# Move to the next stage once the current one reaches ~80% success over several seeds.
# run.timesteps are rough starting budgets: adjust them from eval_curve.csv / training_curves.png.
_NO_OBSTACLES = {"env.min_obstacles": 0, "env.max_obstacles": 0}
_KNOWN_TARGET = {"env.target_sense_range": 20.0}  # larger than the world: the target is found at step 0
_SEARCH_TRAINING = {"ppo.lr_schedule": "linear"}  # search stages: a constant learning rate left the outcome to the seed (33% to 88%)
STAGES: dict[str, dict] = {
    "1_known_fixed": {  # one fixed layout, target known, no obstacles: proves the setup works at all
        **_NO_OBSTACLES, **_KNOWN_TARGET,
        "env.random_start": False, "env.random_target": False, "run.timesteps": 300_000,
    },
    "2_known_random": {  # random start and target, still known and no obstacles
        **_NO_OBSTACLES, **_KNOWN_TARGET, "run.timesteps": 500_000,
    },
    "3_search": {  # target hidden: the swarm must explore
        **_NO_OBSTACLES, **_SEARCH_TRAINING, "run.timesteps": 2_000_000,  # 1M left one seed in five at 62%; 2M gave 93-95% on three
    },
    "4_search_few_obstacles": {  # search plus 1-2 random obstacles
        **_SEARCH_TRAINING, "env.min_obstacles": 1, "env.max_obstacles": 2, "run.timesteps": 2_000_000,  # Stage 3 needed 2M; obstacles add to it
    },
    "5_full": {**_SEARCH_TRAINING, "run.timesteps": 3_000_000},  # defaults: hidden target, 3-5 random obstacles, everything random
}


def _coerce(key: str, current, value):
    expected = type(current)
    if expected is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    ok = (
        isinstance(value, expected)
        and (expected is bool or not isinstance(value, bool))
    )
    if not ok:
        raise ValueError(f"'{key}' expects {expected.__name__}, got {value!r}")
    return value


def apply_overrides(cfg: Config, overrides: list[str]) -> Config:
    """Apply 'section.name=value' strings. Values are parsed as JSON, falling back to plain strings."""
    for item in overrides:
        key, sep, raw = item.partition("=")
        key = key.strip()
        section_name, _, name = key.partition(".")
        section = getattr(cfg, section_name, None)
        if not sep or section_name not in cfg.__dataclass_fields__ or name not in section.__dataclass_fields__:
            raise ValueError(
                f"Bad override '{item}'. Use section.name=value; see --list-params for valid names."
            )
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        setattr(section, name, _coerce(key, getattr(section, name), value))
    return cfg


def apply_stage(cfg: Config, stage: str) -> Config:
    if stage not in STAGES:
        raise ValueError(f"Unknown stage '{stage}'. Choose from: {', '.join(STAGES)}")
    return apply_overrides(cfg, [f"{k}={json.dumps(v)}" for k, v in STAGES[stage].items()])


def from_dict(data: dict) -> Config:
    cfg = Config()
    for section_name, values in data.items():
        if section_name not in cfg.__dataclass_fields__ or not isinstance(values, dict):
            raise ValueError(f"Invalid configuration section: {section_name}")
        apply_overrides(cfg, [f"{section_name}.{key}={json.dumps(value)}" for key, value in values.items()])
    return cfg


def flatten(cfg: Config) -> dict:
    return {
        f"{s.name}.{f.name}": getattr(getattr(cfg, s.name), f.name)
        for s in fields(cfg)
        for f in fields(getattr(cfg, s.name))
    }


def diff_from_default(cfg: Config) -> dict:
    default = flatten(Config())
    return {k: v for k, v in flatten(cfg).items() if default[k] != v}


def source_digest() -> str:
    digest = hashlib.sha256()
    for name in ("config.py", "environment.py", "swarm_vec_env.py", "training.py", "diagnostics.py", "run_experiment.py", "requirements.txt"):
        digest.update(Path(__file__).with_name(name).read_text(encoding="utf-8").encode())
    return digest.hexdigest()


def evaluation_cases(cfg: Config):
    def signature(env):
        return env.num_drones, env.num_rays, env.map_bins or math.ceil(env.world_size / env.explore_cell)

    for name, changes in cfg.run.eval_scenarios.items():
        if not isinstance(name, str) or not name.strip() or name == "training_layout" or not isinstance(changes, dict):
            raise ValueError(f"Invalid evaluation scenario: {name!r}")
        if any(not key.startswith("env.") for key in changes):
            raise ValueError(f"{name}: evaluation scenarios may override only env settings")
        case = deepcopy(cfg)
        case.run.eval_scenarios = {}
        apply_overrides(case, [f"{key}={json.dumps(value)}" for key, value in changes.items()])
        validate(case)
        if signature(case.env) != signature(cfg.env):
            raise ValueError(f"{name}: policy input/output size changes; keep drone count, rays and observed map width fixed")
        yield name, case


def print_params() -> None:
    default = Config()
    for section in fields(default):
        print(f"[{section.name}]")
        for f in fields(getattr(default, section.name)):
            print(f"  {section.name}.{f.name} = {json.dumps(getattr(getattr(default, section.name), f.name))}")
    print("\n[stages]  (use --stage NAME)")
    for name, overrides in STAGES.items():
        print(f"  {name}: {json.dumps(overrides)}")


def validate(cfg: Config) -> None:
    e, r, p = cfg.env, cfg.reward, cfg.ppo
    run = cfg.run
    if run.algorithm not in ("PPO", "A2C", "SAC") or run.architecture not in ("shared", "centralized"):
        raise ValueError("Choose PPO, A2C or SAC and shared or centralized architecture")
    if run.seed < 0 or run.eval_seed < -1 or run.eval_freq < 0 or run.periodic_eval_episodes < 1:
        raise ValueError("Invalid training seed, evaluation seed, frequency or episode count")
    if e.world_size <= 0 or e.explore_cell <= 0 or e.max_steps <= 0:
        raise ValueError("world_size, explore_cell and max_steps must be positive")
    if e.map_bins < 0 or (e.map_bins and math.ceil(e.world_size / e.explore_cell) % e.map_bins):
        raise ValueError("map_bins must be zero or a positive divisor of the native map width in cells")
    if not p.net_arch or any(type(width) is not int or width < 1 for width in p.net_arch):
        raise ValueError("ppo.net_arch must contain positive integer widths")
    if not 0 < p.gamma <= 1:
        raise ValueError("ppo.gamma must be in (0, 1]")
    if run.algorithm == "A2C" and (cfg.a2c.n_steps < 1 or cfg.a2c.learning_rate <= 0 or not 0 <= cfg.a2c.gae_lambda <= 1):
        raise ValueError("Invalid A2C rollout length, learning rate or GAE lambda")
    if run.algorithm == "SAC":
        sac = cfg.sac
        if min(sac.batch_size, sac.train_freq, sac.gradient_steps) < 1 or sac.buffer_size < p.n_envs * cfg.rows_per_swarm or sac.learning_starts < 0 or sac.learning_rate <= 0 or not 0 < sac.tau <= 1:
            raise ValueError("Invalid SAC replay, update or learning settings")
    if e.num_drones < 2:
        raise ValueError("env.num_drones must be at least 2")
    if cfg.run.timesteps <= 0 or cfg.run.eval_episodes <= 0:
        raise ValueError("run.timesteps and run.eval_episodes must be positive")
    if p.n_envs < 1:
        raise ValueError("ppo.n_envs must be at least 1")
    if p.device != "auto" and p.device != "cpu" and not p.device.startswith("cuda"):
        raise ValueError('ppo.device must be "auto", "cpu", "cuda" or "cuda:<index>"')
    if p.lr_schedule not in ("constant", "linear"):
        raise ValueError('ppo.lr_schedule must be "constant" or "linear"')
    if run.algorithm == "PPO" and not (p.n_steps > 0 and p.n_epochs > 0 and 1 < p.batch_size <= p.n_steps * p.n_envs * cfg.rows_per_swarm):
        raise ValueError("PPO needs positive rollout/epoch counts and a minibatch between 2 and the rollout sample count")
    if r.obstacle_weight > 0 and r.obstacle_margin <= 0:
        raise ValueError("reward.obstacle_weight needs reward.obstacle_margin > 0")
    if r.separation_weight > 0 and r.separation_margin <= 0:
        raise ValueError("reward.separation_weight needs reward.separation_margin > 0")
    if e.min_obstacles < 0 or e.max_obstacles < e.min_obstacles:
        raise ValueError("Invalid obstacle count range")
    if e.min_obstacle_radius <= 0 or e.max_obstacle_radius < e.min_obstacle_radius:
        raise ValueError("Invalid obstacle radius range")
    if e.num_rays < 1 or e.vision_range <= 0 or not 0 < e.vision_angle <= 360:
        raise ValueError("Need env.num_rays >= 1, env.vision_range > 0 and 0 < env.vision_angle <= 360")
    if e.success_radius <= 0 or e.drone_radius <= 0:
        raise ValueError("env.success_radius and env.drone_radius must be positive")
    if e.target_sense_range <= 0 or e.explore_cell <= 0:
        raise ValueError("env.target_sense_range and env.explore_cell must be positive")
    if e.target_sense_range < e.success_radius:
        raise ValueError("env.target_sense_range must be >= env.success_radius")
    if e.target_sense_range <= e.explore_cell * math.sqrt(2) / 2:
        raise ValueError("env.target_sense_range must exceed half the cell diagonal (explore_cell * sqrt(2) / 2)")

    spacing = 2 * e.start_spread * math.sin(math.pi / e.num_drones)
    if spacing <= 2 * e.drone_radius:
        raise ValueError(f"env.start_spread too small: start spacing {spacing:.2f} <= 2*drone_radius")
    if r.cohesion_weight > 0 and e.start_spread > e.cohesion_radius:
        raise ValueError("env.start_spread exceeds env.cohesion_radius, so every episode starts penalised")

    lo, hi = e.drone_radius, e.world_size - e.drone_radius
    if e.random_start or e.random_target:
        free = e.world_size - 2 * e.edge_margin
        if e.edge_margin < e.start_spread + e.drone_radius or free <= 0:
            raise ValueError("env.edge_margin must be >= start_spread + drone_radius and < world_size / 2")
        if e.min_start_target_distance >= free:
            raise ValueError("env.min_start_target_distance is too large for the area left by env.edge_margin")
    if not e.random_start:
        reach = e.start_spread + e.start_jitter
        if not all(lo + reach <= v <= hi - reach for v in e.start_center):
            raise ValueError("env.start_center +- (start_spread + start_jitter) leaves the world; move it inward")
    if not e.random_target and not all(lo <= v <= hi for v in e.target):
        raise ValueError("env.target leaves the world")
    if r.wall_weight > 0 and r.wall_margin <= 0:
        raise ValueError(
            "reward.wall_weight needs reward.wall_margin > 0"
        )
    if r.formation_weight < 0 or r.search_formation_weight < 0:
        raise ValueError("reward.formation_weight and reward.search_formation_weight must be non-negative")
    if not 0.0 <= e.action_residual_scale <= 1.0:
        raise ValueError(
            "env.action_residual_scale must be between 0 and 1"
        )
    list(evaluation_cases(cfg))

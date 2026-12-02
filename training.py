"""PPO training with a callback that records outcomes, reward terms and periodic evaluation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import A2C, PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from config import Config
from diagnostics import learned_policy, run_episodes, summarize
from environment import OUTCOMES, REWARD_TERMS, DroneSwarm2D
from swarm_vec_env import SharedPolicyVecEnv


class TrainingMonitor(BaseCallback):
    def __init__(self, cfg: Config, console: bool = True):
        super().__init__()
        self.cfg = cfg
        self.console = console
        self.n_drones = cfg.rows_per_swarm
        self.episodes: list[dict] = []
        self.eval_curve: list[dict] = []
        self._since_log = 0
        self._next_eval = cfg.run.eval_freq

    @property
    def env_steps(self):
        # SB3 counts one timestep per drone row; run.timesteps counts environment steps.
        return self.num_timesteps // self.n_drones

    def _on_training_start(self):
        n_envs = self.training_env.num_envs
        self._acc = [dict.fromkeys(REWARD_TERMS, 0.0) for _ in range(n_envs)]
        self._len = [0] * n_envs

    def _on_step(self):
        for i, (info, done) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
            if i % self.n_drones:  # all drones of a swarm share one episode; log it once
                continue
            for k, v in info["reward_terms"].items():
                self._acc[i][k] += v
            self._len[i] += 1
            if done:
                row = {
                    "timesteps": self.env_steps,
                    "outcome": info["termination"],
                    "reward": sum(self._acc[i].values()),
                    "length": self._len[i],
                    "final_mean_dist": info["mean_target_distance"],
                }
                row.update({f"r_{k}": v for k, v in self._acc[i].items()})
                self.episodes.append(row)
                self._acc[i] = dict.fromkeys(REWARD_TERMS, 0.0)
                self._len[i] = 0

        run = self.cfg.run
        if run.eval_freq and self.env_steps >= self._next_eval:
            self._periodic_eval()
            self._next_eval += run.eval_freq
        return True

    def _periodic_eval(self):
        run = self.cfg.run
        env = self.cfg.env
        random_env = env.start_jitter > 0 or env.random_obstacles or env.random_start or env.random_target
        n = run.periodic_eval_episodes if random_env else 1
        s = summarize(run_episodes(self.cfg, learned_policy(self.model), n, run.seed + 5000, trajectories=False))
        self.eval_curve.append({
            "timesteps": self.env_steps,
            "success_rate": s["success_rate"],
            "collision_rate": s["collision_rate"],
            "mean_reward": s["mean_reward"],
            "mean_final_dist": s["mean_final_dist"],
        })
        self.logger.record("eval/success_rate", s["success_rate"])
        self.logger.record("eval/mean_reward", s["mean_reward"])

    def _on_rollout_end(self):
        recent = self.episodes[self._since_log:]
        self._since_log = len(self.episodes)
        if not recent:
            return
        rate = {o: np.mean([r["outcome"] == o for r in recent]) for o in OUTCOMES}
        for o, v in rate.items():
            self.logger.record(f"outcome/{o}", float(v))
        for k in REWARD_TERMS:
            self.logger.record(f"reward_term/{k}", float(np.mean([r[f"r_{k}"] for r in recent])))
        if self.console:
            print(
                f"[{self.env_steps:>8,}/{self.cfg.run.timesteps:,}] episodes={len(recent):>3} "
                f"success={rate['success']:.0%} obstacle={rate['obstacle']:.0%} boundary={rate['boundary']:.0%} "
                f"drone={rate['drone_collision']:.0%} timeout={rate['timeout']:.0%} "
                f"return={np.mean([r['reward'] for r in recent]):.1f}"
            )


def _log_formats():
    try:
        import torch.utils.tensorboard  # noqa: F401
        return ["csv", "tensorboard"]
    except ImportError:
        return ["csv"]


def train(cfg: Config, run_dir: Path, console: bool = True):
    p = cfg.ppo
    torch.set_num_threads(1)  # tiny MLP: multi-threaded CPU ops add overhead and no speed-up
    env = make_vec_env(
        lambda: DroneSwarm2D(cfg.env, cfg.reward),
        n_envs=p.n_envs,
        seed=cfg.run.seed,
        vec_env_cls=SubprocVecEnv if p.n_envs > 1 else None,
    )
    if cfg.run.architecture == "shared":
        env = SharedPolicyVecEnv(env, cfg.env.num_drones)
    if p.normalize_reward:
        # Observations stay raw, so evaluation and saved models need no normalisation statistics.
        env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=p.gamma)
    logger = None
    try:
        algorithm = cfg.run.algorithm
        if algorithm == "PPO":
            settings = dict(n_steps=p.n_steps, batch_size=p.batch_size, n_epochs=p.n_epochs,
                            gae_lambda=p.gae_lambda, clip_range=p.clip_range, ent_coef=p.ent_coef)
            rate = p.learning_rate
        elif algorithm == "A2C":
            settings = dict(n_steps=cfg.a2c.n_steps, gae_lambda=cfg.a2c.gae_lambda, ent_coef=cfg.a2c.ent_coef)
            rate = cfg.a2c.learning_rate
        else:
            sac = cfg.sac
            settings = dict(buffer_size=sac.buffer_size, learning_starts=sac.learning_starts * cfg.rows_per_swarm,
                            batch_size=sac.batch_size, train_freq=sac.train_freq, gradient_steps=sac.gradient_steps, tau=sac.tau)
            rate = sac.learning_rate
        policy_kwargs = {"net_arch": list(p.net_arch)}
        if algorithm != "SAC":
            policy_kwargs["log_std_init"] = p.log_std_init
        learning_rate = (lambda remaining: rate * max(0.0, remaining)) if p.lr_schedule == "linear" else rate
        model = {"PPO": PPO, "A2C": A2C, "SAC": SAC}[algorithm](
            "MlpPolicy", env, learning_rate=learning_rate,
            gamma=p.gamma, policy_kwargs=policy_kwargs, seed=cfg.run.seed, device=p.device, verbose=0, **settings)
        print(f"{algorithm} network on device: {model.device} (torch {torch.__version__})")
        logger = configure(str(run_dir / "sb3_log"), _log_formats())
        model.set_logger(logger)
        monitor = TrainingMonitor(cfg, console=console)
        model.learn(total_timesteps=cfg.run.timesteps * cfg.rows_per_swarm, callback=monitor)
        model.save(str(run_dir / "model"))
        if isinstance(env, VecNormalize):
            env.save(str(run_dir / "vecnormalize.pkl"))
        return model, monitor
    finally:
        try:
            if logger is not None:
                logger.close()
        finally:
            env.close()

"""Train, evaluate against baselines, diagnose failures and write a report for one experiment.

Examples:
  python run_experiment.py --list-params                      # parameters, defaults and stages
  python run_experiment.py --stage 1_known_fixed --seed 1     # curriculum preset from config.STAGES
  python run_experiment.py --stage 3_search --name search_lr --set ppo.learning_rate=1e-4 --hypothesis "slower lr is steadier"
  python run_experiment.py --name stronger_crash --set reward.collision_penalty=30
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from importlib.metadata import version
from tempfile import mkdtemp
from time import perf_counter
from datetime import datetime
from pathlib import Path

import config as cfgmod


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def save_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def hardware_info():
    """Where the run executed, so CPU and GPU runs can be told apart later."""
    import os
    import socket

    import torch
    gpu = torch.cuda.is_available()
    return {
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "virtual_env": os.environ.get("VIRTUAL_ENV"),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": gpu,
        "gpu_name": torch.cuda.get_device_name(0) if gpu else None,
    }


def make_run_dir(name, root=Path("runs")):
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    root.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix=f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{safe}_", dir=root))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", help="short experiment name (run.name)")
    p.add_argument("--hypothesis", help="what you expect this run to show (run.hypothesis)")
    p.add_argument("--timesteps", type=int, help="training budget in swarm environment steps")
    p.add_argument("--algorithm", choices=["PPO", "A2C", "SAC"])
    p.add_argument("--architecture", choices=["shared", "centralized"])
    p.add_argument("--episodes", type=int, help="final evaluation episodes (run.eval_episodes)")
    p.add_argument("--seed", type=int, help="training seed (run.seed)")
    p.add_argument("--stage", choices=list(cfgmod.STAGES), help="curriculum preset (see config.STAGES); applied before --set")
    p.add_argument("--config", help="JSON file with a (partial) config; applied before --stage")
    p.add_argument("--set", nargs="+", action="extend", default=[], metavar="SECTION.NAME=VALUE",
                   help="override any parameter, e.g. reward.collision_penalty=20")
    p.add_argument("--no-gif", action="store_true", help="skip GIF generation")
    p.add_argument("--list-params", action="store_true", help="print every tunable parameter and exit")
    return p.parse_args()


def build_config(args):
    cfg = cfgmod.Config()
    if args.config:
        file_cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        cfg = cfgmod.from_dict(file_cfg)
    if args.stage:
        cfgmod.apply_stage(cfg, args.stage)
    shortcuts = {"name": args.name or args.stage, "hypothesis": args.hypothesis, "timesteps": args.timesteps,
                 "eval_episodes": args.episodes, "seed": args.seed, "algorithm": args.algorithm, "architecture": args.architecture}
    overrides = [f"run.{k}={json.dumps(v)}" for k, v in shortcuts.items() if v is not None]
    cfgmod.apply_overrides(cfg, overrides + args.set)
    if args.no_gif:
        cfg.run.gif = False
    cfgmod.validate(cfg)
    return cfg


def main():
    args = parse_args()
    if args.list_params:
        cfgmod.print_params()
        return
    run_config(build_config(args))


def run_config(cfg, root=Path("runs")):
    from diagnostics import (
        diagnose, learned_policy, plot_reward_breakdown, plot_trajectories, plot_training,
        random_policy, run_episodes, save_gif, straight_policy, strip_traj, summarize, write_report,
    )
    from training import train

    cfgmod.validate(cfg)
    run = cfg.run
    algorithm = run.algorithm
    overrides = cfgmod.diff_from_default(cfg)

    run_dir = make_run_dir(cfg.run.name, root)
    commit = git_commit()
    save_json(run_dir / "config.json", cfg.to_dict())
    metadata = {
        "status": "running", "started_at": datetime.now().astimezone().isoformat(),
        "git_commit": commit, "python": sys.version, "command": sys.argv, "hardware": hardware_info(),
        "source_digest": cfgmod.source_digest(),
        "packages": {name: version(name) for name in ("stable-baselines3", "gymnasium", "numpy", "torch")},
    }
    save_json(run_dir / "metadata.json", metadata)
    for source in ("environment.py", "config.py"):
        shutil.copy2(Path(__file__).with_name(source), run_dir / source)

    print(f"\nExperiment: {cfg.run.name}  ->  {run_dir.resolve()}")
    if cfg.run.hypothesis:
        print(f"Hypothesis: {cfg.run.hypothesis}")
    changed = {k: v for k, v in overrides.items() if not k.startswith("run.")}
    print("Changes vs defaults:", json.dumps(changed) if changed else "none")

    try:
        print(f"\n1/4 Training {algorithm} ({run.architecture})")
        started = perf_counter()
        model, monitor = train(cfg, run_dir)
        training_seconds = perf_counter() - started
        save_csv(run_dir / "training_episodes.csv", monitor.episodes)
        save_csv(run_dir / "eval_curve.csv", monitor.eval_curve)

        print(f"\n2/4 Evaluating {algorithm} and baselines on identical seeds")
        seed0 = run.eval_seed if run.eval_seed >= 0 else run.seed + 1000
        policies = {
            "Random": random_policy,
            "Straight": straight_policy,
            algorithm: learned_policy(model),
        }
        results = {name: run_episodes(cfg, factory, run.eval_episodes, seed0, trajectories=run.plots or run.gif) for name, factory in policies.items()}
        summaries = {name: summarize(rows) for name, rows in results.items()}
        metrics_file = f"episode_metrics_{algorithm.lower()}.csv"
        save_csv(run_dir / metrics_file, strip_traj(results[algorithm]))
        save_csv(run_dir / "episode_metrics_baselines.csv",
                 [{"policy": n, **r} for n in ("Random", "Straight") for r in strip_traj(results[n])])

        scenarios = {}
        scenario_rows = []
        for label, case in cfgmod.evaluation_cases(cfg):
            scenarios[label] = {}
            for name, factory in policies.items():
                rows = run_episodes(case, factory, run.eval_episodes, seed0, trajectories=False)
                scenarios[label][name] = summarize(rows)
                scenario_rows.extend({"scenario": label, "policy": name, **row} for row in rows)
        save_csv(run_dir / "episode_metrics_scenarios.csv", scenario_rows)

        print("\n3/4 Diagnosing")
        diagnosis = diagnose(cfg, summaries, monitor.episodes, monitor.eval_curve)
        if run.plots:
            plot_trajectories(results, cfg, run_dir / "trajectories.png")
            plot_reward_breakdown(summaries[algorithm], run_dir / "reward_breakdown.png", algorithm)
            plot_training(monitor.episodes, monitor.eval_curve, monitor.env_steps, run_dir / "training_curves.png")

        files = ["report.md", "results.json"] + sorted(path.name for path in run_dir.iterdir())
        if run.gif:
            print("\n4/4 Recording GIFs")
            ppo_rows = results[algorithm]
            save_gif(cfg, ppo_rows[0], run_dir / "episode_first.gif", f"{algorithm} seed {ppo_rows[0]['seed']}", policies[algorithm])
            files.append("episode_first.gif")
            failure = next((r for r in ppo_rows if not r["success"]), None)
            if failure is not None and failure is not ppo_rows[0]:
                save_gif(cfg, failure, run_dir / "episode_failure.gif", f"{algorithm} seed {failure['seed']}", policies[algorithm])
                files.append("episode_failure.gif")

        save_json(run_dir / "results.json", {
            "name": run.name, "hypothesis": run.hypothesis, "seed": run.seed, "overrides": overrides,
            "summaries": summaries, "diagnosis": diagnosis, "eval_curve": monitor.eval_curve,
            "algorithm": algorithm, "architecture": run.architecture, "eval_seed": seed0, "scenarios": scenarios,
            "actual_env_steps": monitor.env_steps, "training_seconds": training_seconds,
        })
        write_report(run_dir / "report.md", cfg, overrides, summaries, diagnosis, monitor.episodes, files)
        metadata.update({"status": "completed", "completed_at": datetime.now().astimezone().isoformat()})
        save_json(run_dir / "metadata.json", metadata)
    except Exception as error:
        metadata.update({"status": "failed", "failed_at": datetime.now().astimezone().isoformat(), "error": repr(error)})
        save_json(run_dir / "metadata.json", metadata)
        raise

    print("\n" + "=" * 70)
    for name, s in summaries.items():
        lo, hi = s["success_ci95"]
        print(f"{name:<7} success {s['success_rate']:.0%} [{lo:.0%}-{hi:.0%}]  collision {s['collision_rate']:.0%}  "
              f"timeout {s['outcome_rates']['timeout']:.0%}  return {s['mean_reward']:.1f}")
    print("\nDiagnosis:")
    for d in diagnosis:
        print(f"  - {d['finding']}\n      Try: {d['suggestion']}")
    print(f"\nFull report: {(run_dir / 'report.md').resolve()}")


if __name__ == "__main__":
    main()

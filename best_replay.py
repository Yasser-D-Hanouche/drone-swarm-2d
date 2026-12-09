"""Publish the best logged held-out episode from a complete study. Only load models from trusted runs."""
import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_runs import load_runs, write_comparison
from config import from_dict, source_digest
from study import expand, matching_results


def rank(row):
    success = row["outcome"] == "success"
    found = row["target_found"] == "True"
    progress = (-int(row["steps"]) if success else -float(row["final_worst_dist"]) if found else float(row["searched_fraction"]))
    return success, found, progress, float(row["reward"]), -int(row["seed"])


def best_logged(root, jobs):
    matches = matching_results(root, jobs, source_digest())
    if len(matches) != len(jobs):
        matches = matching_results(root, jobs, None)  # allow earlier complete batches with a matching simulator
    if len(matches) != len(jobs):
        raise ValueError(f"{root}: only {len(matches)}/{len(jobs)} matching jobs completed")
    runs = list(matches.values())
    revisions = {json.loads((d / "metadata.json").read_text())["source_digest"] for d in runs}
    if len(revisions) != 1:
        raise ValueError("Won't rank different training revisions together; use a single batch directory")
    choices = []
    for d in runs:
        cfg = from_dict(json.loads((d / "config.json").read_text(encoding="utf-8")))
        with (d / f"episode_metrics_{cfg.run.algorithm.lower()}.csv").open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        first = cfg.run.eval_seed if cfg.run.eval_seed >= 0 else cfg.run.seed + 1000
        if sorted(int(r["seed"]) for r in rows) != list(range(first, first + cfg.run.eval_episodes)):
            raise ValueError(f"{d}: incomplete or duplicate evaluation layouts")
        row = max(rows, key=rank)
        choices.append((d, cfg, row))
    winner = max(choices, key=lambda x: (rank(x[2]), -x[1].run.seed))
    return runs, winner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("--output", type=Path, default=Path("runs/studies"))
    args = parser.parse_args()
    document = json.loads(Path(__file__).with_name("studies.json").read_text(encoding="utf-8"))
    root = args.output / args.study
    runs, (directory, cfg, logged) = best_logged(root, list(expand(document, args.study)))
    if (directory / "environment.py").read_text(encoding="utf-8") != Path(__file__).with_name("environment.py").read_text(encoding="utf-8"):
        raise ValueError("Simulator differs from the saved training snapshot; replay using the matching revision")

    import torch
    from stable_baselines3 import A2C, PPO, SAC
    from diagnostics import learned_policy, run_episodes, save_gif

    torch.set_num_threads(1)
    model = {"PPO": PPO, "A2C": A2C, "SAC": SAC}[cfg.run.algorithm].load(directory / "model.zip", device="cpu")
    policy = learned_policy(model)
    row, = run_episodes(cfg, policy, 1, int(logged["seed"]))
    if (row["outcome"] != logged["outcome"] or row["steps"] != int(logged["steps"])
            or not math.isclose(row["reward"], float(logged["reward"]), rel_tol=1e-4, abs_tol=0.01)):
        raise RuntimeError(f"Replay does not match archived episode {logged['seed']} in {directory}")
    title = f"{cfg.run.algorithm} | train {cfg.run.seed} | layout {row['seed']} | {row['outcome']}"
    with TemporaryDirectory(dir=root) as tmp:
        gif = Path(tmp) / "episode_best.gif"
        save_gif(cfg, row, gif, title, policy, strict=True)
        gif.replace(root / gif.name)
    details = {"run": directory.name, "training_seed": cfg.run.seed, "layout_seed": row["seed"],
               "outcome": row["outcome"], "steps": row["steps"], "return": row["reward"]}
    (root / "best_episode.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    write_comparison(load_runs(root, set(runs)), root, plots=True)
    print(f"{root / 'episode_best.gif'}: {title}")


if __name__ == "__main__":
    main()

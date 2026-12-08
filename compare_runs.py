"""Compare compatible experiments in runs/. Count distinct training seeds, not repeated attempts.

  python compare_runs.py            # all runs
  python compare_runs.py --last 5   # most recent 5 experiment names
  python compare_runs.py --md       # also write runs/comparison.md
"""
import argparse
import csv
import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from statistics import mean, stdev


def load_runs(root, directories=None):
    groups = OrderedDict()
    for path in sorted(root.glob("*/results.json")):
        if directories is not None and path.parent not in directories:
            continue
        meta = path.with_name("metadata.json")
        metadata = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
        if metadata.get("status", "completed") != "completed":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        config_path = path.with_name("config.json")
        if config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            settings = {f"{section}.{key}": value for section, values in config.items() for key, value in values.items()}
        else:
            settings = data["overrides"]
        settings = {key: value for key, value in settings.items() if key not in ("run.seed", "run.name", "run.hypothesis", "run.gif")}
        version = [metadata.get("source_digest") or metadata.get("git_commit"), metadata.get("packages")]
        group = (data["name"], json.dumps(version, sort_keys=True), json.dumps(settings, sort_keys=True))
        groups.setdefault(group, {})[data["seed"]] = data
        groups.move_to_end(group)
    return {key: list(by_seed.values()) for key, by_seed in groups.items()}


def comparison_rows(groups):
    for group, runs in groups.items():
        first = runs[0]
        algorithm = first.get("algorithm", "PPO")
        identity = hashlib.sha256(json.dumps(group).encode()).hexdigest()[:10]
        for scenario in ["training_layout", *first.get("scenarios", {})]:
            summaries = [run["summaries"] if scenario == "training_layout" else run["scenarios"][scenario] for run in runs]
            for policy in summaries[0]:
                stats = [summary[policy] for summary in summaries]
                success = [100 * value["success_rate"] for value in stats]
                yield {
                    "experiment": group[0], "config_id": identity, "algorithm": algorithm,
                    "architecture": first.get("architecture", "shared"), "scenario": scenario, "policy": policy,
                    "training_seeds": len(runs), "seeds": ",".join(str(run["seed"]) for run in runs),
                    "success_pct": mean(success), "seed_sd_pct": stdev(success) if len(success) > 1 else None,
                    "found_pct": mean(100 * value["found_rate"] for value in stats) if all("found_rate" in v for v in stats) else None,
                    "collision_pct": mean(100 * value["collision_rate"] for value in stats),
                    "timeout_pct": mean(100 * value["outcome_rates"]["timeout"] for value in stats),
                    "mean_return": mean(value["mean_reward"] for value in stats),
                    "final_distance": mean(value["mean_final_dist"] for value in stats),
                    "actual_env_steps": mean(run["actual_env_steps"] for run in runs) if policy == algorithm and "actual_env_steps" in first else None,
                    "training_seconds": mean(run["training_seconds"] for run in runs) if policy == algorithm and "training_seconds" in first else None,
                    "changes": json.dumps({key: value for key, value in first["overrides"].items() if key not in ("run.seed", "run.name", "run.hypothesis")}, sort_keys=True),
                }


def write_comparison(groups, root=None, plots=False):
    rows = list(comparison_rows(groups))
    if not rows:
        return
    keys = ["experiment", "config_id", "scenario", "policy", "training_seeds", "found_pct", "success_pct", "seed_sd_pct", "collision_pct", "timeout_pct"]
    def format_cell(value):
        return "n/a" if value is None else f"{value:.1f}" if isinstance(value, float) else str(value)
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines.extend("| " + " | ".join(format_cell(row[key]) for key in keys) + " |" for row in rows)
    lines.extend(["", "Success is averaged across training seeds. SD is the sample standard deviation, not a confidence interval. Baseline evaluations on repeated layout seeds are not independent replicates."])
    print("\n".join(lines))
    if root is None:
        return
    (root / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (root / "comparison.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        learned = [row for row in rows if row["policy"] == row["algorithm"]]
        positions = range(len(learned))
        fig, axis = plt.subplots(figsize=(10, max(3, len(learned) * 0.45 + 1)))
        axis.barh(positions, [row["success_pct"] for row in learned], xerr=[row["seed_sd_pct"] or 0 for row in learned])
        axis.set_yticks(list(positions), labels=[f"{row['experiment']} / {row['scenario']} ({row['config_id']})" for row in learned])
        axis.set_xlabel("Success (%) across training seeds; bars show mean, whiskers show sample SD")
        axis.invert_yaxis()
        fig.tight_layout()
        fig.savefig(root / "comparison.png", dpi=130)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--last", type=int, help="only the N most recent experiment names")
    parser.add_argument("--md", action="store_true", help="write runs/comparison.md")
    parser.add_argument("--plot", action="store_true", help="also export CSV, Markdown and a comparison plot")
    args = parser.parse_args()

    groups = load_runs(Path(args.runs_dir))
    if not groups:
        print("No completed runs found.")
        return
    names = list(groups)[-args.last:] if args.last else list(groups)

    write_comparison({name: groups[name] for name in names}, Path(args.runs_dir) if args.md or args.plot else None, args.plot)


if __name__ == "__main__":
    main()

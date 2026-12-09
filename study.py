"""Preview, run, resume, or report a reproducible experiment grid."""
import argparse
import itertools
import json
from pathlib import Path

import config
from compare_runs import load_runs, write_comparison


def expand(document, name, overrides=()):
    defaults = document.get("defaults", {})
    study = document["studies"][name]
    spec = {**defaults, **study}
    unknown = set(spec) - {"stage", "settings", "variants", "grid", "seeds"}
    if unknown:
        raise ValueError(f"Unknown study options: {sorted(unknown)}")
    base = {**defaults.get("settings", {}), **study.get("settings", {})}
    seeds = spec["seeds"]
    variants = spec.get("variants", {"reference": {}})
    grid = spec.get("grid", {})
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Training seeds must be distinct nonnegative integers")
    if not variants or any(not isinstance(axis, list) or not axis for axis in grid.values()):
        raise ValueError("Variants and grid axes cannot be empty")
    seen = set()
    for label, variant in variants.items():
        for values in itertools.product(*grid.values()):
            axes = dict(zip(grid, values))
            labels = [str(label)] if label != "reference" or not axes else []
            labels.extend(f"{key.split('.')[-1]}-{value}" for key, value in axes.items())
            for seed in seeds:
                cfg = config.Config()
                if spec.get("stage"):
                    config.apply_stage(cfg, spec["stage"])
                settings = {**base, **variant, **axes}
                config.apply_overrides(cfg, [f"{key}={json.dumps(value)}" for key, value in settings.items()] + list(overrides))
                cfg.run.name = name + "_" + "_".join(labels)
                cfg.run.seed = seed
                config.validate(cfg)
                signature = cfg.to_dict()
                signature["run"].pop("name")
                identity = json.dumps(signature, sort_keys=True)
                if identity in seen:
                    raise ValueError("Duplicate study condition; check grid values, overrides and variant definitions")
                seen.add(identity)
                yield cfg


def matching_results(root, jobs, digest):
    expected = {json.dumps(cfg.to_dict(), sort_keys=True) for cfg in jobs}
    matches = {}
    for path in sorted(root.glob("*/metadata.json")):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if metadata.get("status") != "completed" or (digest is not None and metadata.get("source_digest") != digest):
            continue
        directory = path.parent
        if not (directory / "results.json").is_file():
            continue
        key = json.dumps(json.loads((directory / "config.json").read_text(encoding="utf-8")), sort_keys=True)
        if key in expected:
            matches[key] = directory
    return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", help="preset name from the study file")
    parser.add_argument("--file", type=Path, default=Path(__file__).with_name("studies.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/studies"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true", help="print the grid without creating files (default)")
    mode.add_argument("--run", action="store_true", help="execute unfinished jobs; completed matching jobs are skipped")
    mode.add_argument("--report", action="store_true", help="report completed jobs in this exact study")
    parser.add_argument("--index", type=int, help="run only one zero-based grid row (for Slurm arrays)")
    parser.add_argument("--set", nargs="+", default=[], metavar="SECTION.KEY=VALUE")
    args = parser.parse_args()
    document = json.loads(args.file.read_text(encoding="utf-8"))
    if args.study not in document["studies"] or not all(char.isalnum() or char in "-_" for char in args.study):
        parser.error("Choose a study from: " + ", ".join(document["studies"]))
    if any(item.partition("=")[0] in ("run.seed", "run.name") for item in args.set):
        parser.error("Set training seeds in the study file; names are generated from the grid")
    jobs = list(expand(document, args.study, args.set))
    if args.index is not None and not 0 <= args.index < len(jobs):
        parser.error(f"--index must be between 0 and {len(jobs) - 1}")
    root = args.output / args.study
    digest = config.source_digest()
    matches = matching_results(root, jobs, digest)
    print(f"{len(jobs)} jobs | {sum(cfg.run.timesteps for cfg in jobs):,} requested training steps | {len(matches)} completed")
    for index, cfg in enumerate(jobs):
        if args.index is not None and index != args.index:
            continue
        key = json.dumps(cfg.to_dict(), sort_keys=True)
        low, high = cfg.env.obstacle_count_range if cfg.env.random_obstacles else (len(cfg.env.obstacles),) * 2
        print(f"[{index}] {cfg.run.name} seed={cfg.run.seed} steps={cfg.run.timesteps:,} "
              f"arena={cfg.env.world_size:g}m square obstacles={low}-{high} {'completed' if key in matches else 'pending'}")
        if args.run and key not in matches:
            from run_experiment import run_config
            run_config(cfg, root)
    if args.report or (args.run and args.index is None):
        matches = matching_results(root, jobs, digest)
        if not matches:
            print("No completed matching jobs to report.")
            return
        print(f"Reporting {len(matches)}/{len(jobs)} planned jobs.")
        write_comparison(load_runs(root, set(matches.values())), root, plots=True)


if __name__ == "__main__":
    main()
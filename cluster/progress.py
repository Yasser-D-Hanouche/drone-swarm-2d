"""Show how far a (running) training run is, from its sb3_log/progress.csv.

    python cluster/progress.py                     # newest folder in runs/
    python cluster/progress.py runs/<run_folder>   # a specific run
    watch -n 30 python cluster/progress.py         # refresh every 30 s (Ctrl+C to stop)

Uses only the standard library, so any python3 works (no venv needed).
"""
import csv
import json
import sys
from pathlib import Path

runs = Path(__file__).resolve().parent.parent / "runs"
if len(sys.argv) > 1:
    run = Path(sys.argv[1])
else:
    latest = max(runs.rglob("metadata.json"), key=lambda path: path.stat().st_mtime, default=None)
    if latest is None:
        sys.exit("No runs found.")
    run = latest.parent
log = run / "sb3_log" / "progress.csv"
if not log.exists():
    sys.exit(f"{run.name}: no progress yet (training has not finished its first update)")

with log.open(encoding="utf-8") as source:
    rows = [row for row in csv.DictReader(source) if row.get("time/total_timesteps") and row.get("time/time_elapsed")]
if not rows:
    sys.exit(f"{run.name}: no progress yet")
cfg = json.load(open(run / "config.json"))
last = rows[-1]
total = cfg["run"]["timesteps"]
rows_per_swarm = cfg["env"]["num_drones"] if cfg["run"].get("architecture", "shared") == "shared" else 1
steps = int(float(last["time/total_timesteps"])) // rows_per_swarm
elapsed = float(last["time/time_elapsed"])
eta = max(0, total - steps) * elapsed / max(steps, 1)

evals = [r for r in rows if r.get("eval/success_rate")]
status = json.load(open(run / "metadata.json")).get("status", "?")

print(f"{run.name}  [{status}]")
print(f"  progress  {steps:,}/{total:,} env steps ({steps / total:.1%})")
print(f"  time      {elapsed / 60:.1f} min elapsed, ~{eta / 60:.1f} min left in training (evaluation and report follow)")
if last.get("outcome/success"):
    print(f"  training  success {float(last['outcome/success']):.0%} in the last rollout")
if evals:
    print(f"  eval      success {float(evals[-1]['eval/success_rate']):.0%} at the latest periodic evaluation")

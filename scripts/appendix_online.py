"""Appendix J.7. Run single-generation and one-restart policies with a local backend."""
import argparse
from dataclasses import asdict
from importlib import import_module
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from trajuq.appendix_online import DESIGNS, run_online


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=tuple(DESIGNS))
    p.add_argument("--config", required=True, type=Path, help="Task-specific online protocol JSON")
    p.add_argument("--out", required=True, type=Path, help="New output directory")
    p.add_argument("--backend", default="trajuq.online_backend:build",
                   help="Trusted local module:factory implementing the online interface")
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output directory")
    settings = json.loads(args.config.read_text(encoding="utf8"))
    if settings["task"] != args.task:
        p.error("Task and settings must agree")
    if (not settings.get("questions") or not settings.get("splits")
            or "<test_fold_id>" in settings["splits"]
            or any(not settings.get(k) for k in ("seeds", "readout_grid", "thresholds"))
            or any(settings.get(k) is None for k in (
                "training_seed", "fit_k", "label_draws", "threshold_tie_break",
                "random_restart_probability", "random_observation"))):
        p.error("Complete the online protocol and fold assignments first. See configs/appendix_j/README.md")
    module, sep, name = args.backend.partition(":")
    if not sep or not module or not name:
        p.error("Specify the backend as module:factory")
    factory = getattr(import_module(module), name)
    with Path(settings["questions"]).open(encoding="utf8") as stream:
        questions = [json.loads(line) for line in stream if line.strip()]
    if not all(isinstance(q["prompt"], str) and q["prompt"].strip() and "reference_answer" in q
               and q.get("task", args.task) == args.task for q in questions):
        p.error("Expected task-specific IDs, prompts and references")
    with threadpool_limits(limits=1):
        rows, calibration, by_seed, report = run_online(args.task, settings, questions, factory)
    args.out.mkdir(parents=True, exist_ok=False)
    for filename, frame in (("decisions", rows), ("calibration", calibration),
                            ("by_seed", by_seed), ("policies", report)):
        frame.to_csv(args.out / (filename + ".csv"), index=False)
    protocol = {k: settings[k] for k in (
        "task", "model", "seeds", "training_seed", "splits", "thresholds", "threshold_tie_break",
        "random_restart_probability", "random_observation", "fit_k", "label_draws", "readout_grid")}
    protocol.update(backend=args.backend, design=asdict(DESIGNS[args.task]), question_count=len(questions))
    (args.out / "run.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

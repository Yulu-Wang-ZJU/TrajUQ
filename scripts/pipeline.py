"""Plan or run the QA pipeline. By default only print the commands."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

TASKS = ("mmlu_pro", "strategyqa", "triviaqa")
ROOT = Path(__file__).resolve().parents[1]
SMOKE = Path("configs/Qwen2.5_7b.json")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Offline StrategyQA fixture")
    mode.add_argument("--study", action="store_true", help="All 13 configurations on all three tasks")
    mode.add_argument("--configs", type=Path, nargs="+", help="Collect a subset of configurations")
    mode.add_argument("--nodes", type=Path, nargs="+", help="Reuse completed collection directories")
    p.add_argument("--datasets", choices=TASKS, nargs="+", help="Tasks for --configs")
    p.add_argument("--candidates", action="store_true", help="Include TriviaQA selection for --nodes")
    p.add_argument("--nli-model", type=Path, help="Local NLI model for the five extra baselines including SRE-UQ")
    p.add_argument("--device", default="cpu", help="Device for the local NLI evaluator")
    p.add_argument("--readouts", type=Path, help="Report only from existing crossfit outputs with --nodes")
    p.add_argument("--baselines", type=Path, nargs="+", help="Saved baseline directories for --readouts")
    p.add_argument("--appendix-qa", action="store_true",
                   help="Also schedule J.3 through J.6 for --study")
    p.add_argument("--plot", action="store_true", help="Generate optional PDF figures")
    p.add_argument("--out", type=Path, required=True, help="A new run directory")
    p.add_argument("--execute", action="store_true", help="Run the plan from the repository root")
    a = p.parse_args()
    if bool(a.configs) != bool(a.datasets):
        p.error("Specify --configs and --datasets together")
    if (a.candidates or a.readouts) and not a.nodes:
        p.error("--readouts and --candidates are for --nodes. Collection includes selection for TriviaQA.")
    if a.baselines and not a.readouts:
        p.error("--baselines requires --readouts")
    if a.nli_model and (a.smoke or a.readouts):
        p.error("Use --nli-model for a model run that computes new baselines")
    if a.appendix_qa and not a.study:
        p.error("--appendix-qa requires --study. For existing nodes use the individual Appendix J commands.")
    if a.study and not a.nli_model:
        p.error("--study includes all Table 2 baselines. Supply --nli-model and the SRE-UQ dependencies.")
    if a.execute and (Path.cwd().resolve() != ROOT or a.out.exists()):
        p.error("Run from the repository root and choose a new output directory")
    return a


def plan(a):
    jobs = []

    def add(module, *args):
        jobs.append([sys.executable, "-m", "scripts." + module, *map(str, args)])

    dest = a.out
    nodes = list(a.nodes or [])
    select = a.candidates
    if not nodes:
        if a.study:
            configs = sorted(p.relative_to(ROOT) for p in (ROOT / "configs").glob("*.json"))
            if len(configs) != 13:
                raise ValueError("Expected the thirteen study configurations")
            datasets = TASKS
        elif a.smoke:
            configs, datasets = [SMOKE], ["strategyqa"]
        else:
            configs, datasets = a.configs, a.datasets
        select = "triviaqa" in datasets
        for config in configs:
            for task in datasets:
                node = dest / "nodes" / config.stem / task
                if node in nodes:
                    raise ValueError(f"Duplicate collection destination: {node}")
                add("collect", "--config", config, "--dataset", task,
                    "--smoke" if a.smoke else "--local-files-only", "--out", node)
                nodes.append(node)

    readouts = a.readouts or dest / "readouts"
    baselines = list(a.baselines or [])
    if not a.readouts:
        add("crossfit", "--nodes", *nodes, "--protocol", "both", "--budget-grid",
            *(["--candidates"] if select else []), "--out", readouts)
        baselines.append(dest / "cpu-baselines")
        add("baselines", "--nodes", *nodes, "--out", baselines[0])
        if a.nli_model:
            baselines.append(dest / "semantic-baselines")
            add("baselines", "--nodes", *nodes, "--methods", "sep_probe", "semantic_entropy",
                "kle", "semantic_density", "semantic_renyi_qtn", "--nli-model", a.nli_model,
                "--device", a.device, "--out", baselines[-1])

    inputs = ["--nodes", *nodes, "--predictions", readouts]
    # Check the common collection and fitting scope before emitting secondary reports.
    add("tables", *inputs, *(["--baselines", *baselines] if baselines else []), "--out", dest / "tables")
    add("score", *inputs, *baselines, "--by-task", "--bootstrap", "--out", dest / "metrics.csv")
    plot = ["--plot"] if a.plot else []
    add("budget", *inputs, "--out", dest / "budget", *plot)
    add("screen", *inputs, "--out", dest / "screening", *plot)
    if select:
        add("select_candidates", "--candidates", readouts / "candidates.csv",
            "--out", dest / "selection", *plot)
    if a.appendix_qa:
        root = dest / "nodes"
        appendix = dest / "appendix_j"
        for experiment in ("kernel", "supervised", "bandwidth"):
            add("appendix_qa", "--experiment", experiment, "--study-root", root,
                "--out", appendix / experiment)
        add("appendix_transfer", "--nodes", *(root / "Qwen2.5_7b" / task for task in TASKS),
            "--out", appendix / "transfer")
    return jobs


def main():
    args = parse_args()
    jobs = plan(args)
    for job in jobs:
        print(subprocess.list2cmdline(job) if sys.platform == "win32" else shlex.join(job), flush=True)
    if not args.execute:
        return
    if args.plot:
        from importlib.util import find_spec
        if find_spec("matplotlib") is None:
            raise SystemExit("Install requirements-plots.txt or omit --plot")
    if args.nli_model:
        from importlib.util import find_spec
        if not args.nli_model.is_dir() or find_spec("uq_utils_new") is None:
            raise SystemExit("Check the local NLI path and SRE-UQ imports in docs/baselines.md")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "commands.json").write_text(json.dumps(jobs, indent=2), encoding="utf8")
    for job in jobs:
        subprocess.run(job, check=True)
    (args.out / "COMPLETE").write_text("All requested commands finished.\n", encoding="utf8")


if __name__ == "__main__":
    main()

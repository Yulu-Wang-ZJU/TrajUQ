"""Run one QA comparison from Appendix J using completed model/task nodes."""
import argparse
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from trajuq.appendix_qa import TASKS, check_qa_collection, evaluate_questions, fit_outer_fold
from trajuq.scoring import POOL_WEIGHTING
from trajuq.crossfit import FOLDS, Node, check_collection_scope


def load_nodes(args):
    if args.study_root:
        if args.experiment == "supervised":
            paths = [args.study_root / "Qwen2.5_72b" / "strategyqa"]
        else:
            configs = sorted((Path(__file__).resolve().parents[1] / "configs").glob("*.json"))
            if len(configs) != 13:
                raise ValueError("Expected the thirteen QA checkpoint configurations")
            paths = [args.study_root / cfg.stem / task for cfg in configs for task in TASKS]
    else:
        paths = args.nodes
    nodes = [Node(path) for path in paths]
    check_collection_scope(nodes)
    pairs = {(n.model, n.dataset) for n in nodes}
    if len(pairs) != len(nodes):
        raise ValueError("Supply distinct QA nodes from model collection")
    for node in nodes:
        check_qa_collection(node)
    if args.experiment == "supervised" and pairs != {("Qwen2.5-72B", "strategyqa")}:
        raise ValueError("J.5 uses only the Qwen2.5-72B-Instruct StrategyQA node")
    if args.experiment != "supervised" and args.study_root and len(pairs) != 39:
        raise ValueError("The pooled study uses 39 model/task pairs")
    return nodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=("kernel", "supervised", "bandwidth"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--nodes", type=Path, nargs="+", help="Explicit model/task directories")
    source.add_argument("--study-root", type=Path, help="The nodes/ directory produced by scripts.pipeline")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1 or args.out.exists():
        parser.error("Choose a positive thread count and a new output directory")
    nodes = load_nodes(args)
    args.out.mkdir(parents=True, exist_ok=False)
    scope = ("strategyqa_72b" if args.experiment == "supervised" else
             "pooled_39" if len(nodes) == 39 else "subset")
    collection = nodes[0].meta.get("collection_protocol") or "unversioned"
    info = dict(pool_weighting=POOL_WEIGHTING, experiment=args.experiment, scope=scope, collection_protocol=collection,
                folds=list(FOLDS), depths=[16, 64],
                nodes=[dict(model=n.model, dataset=n.dataset, run_id=n.meta.get("run_id"),
                            collection_id=n.meta.get("collection_id")) for n in nodes])
    if args.experiment == "kernel":
        info.update(mean_kernel="Gaussian on standardized logit of endpoint mean",
                    mean_bandwidth="training median times beta selected per fold, width and arm",
                    point_bandwidth="training median without beta")
    (args.out / "run.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    predictions, selections = [], []
    with threadpool_limits(limits=args.threads):
        for outer in FOLDS:
            print(args.experiment, "outer fold", outer, flush=True)
            output, grid = fit_outer_fold(nodes, outer, args.experiment)
            for name, frame in (("predictions", output), ("tuning", grid)):
                frame.to_csv(args.out / f"{name}.csv", mode="a", index=False, header=outer == 0)
            predictions.append(output)
            selections.append(grid.loc[grid.selected])
    summary = evaluate_questions(nodes, pd.concat(predictions, ignore_index=True))
    summary.assign(scope=scope, collection_protocol=collection).to_csv(args.out / "summary.csv", index=False)
    pd.concat(selections, ignore_index=True).to_csv(args.out / "selected.csv", index=False)
    (args.out / "COMPLETE").write_text("All five folds finished.\n", encoding="utf8")


if __name__ == "__main__":
    main()

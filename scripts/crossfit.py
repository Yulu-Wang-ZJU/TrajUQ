"""Train cross-fitted readouts on a set of model/task directories."""
import argparse
import json
from pathlib import Path
import pandas as pd
from threadpoolctl import threadpool_limits
from trajuq.scoring import POOL_WEIGHTING
from trajuq.crossfit import Node, DEFAULT_QUESTIONS, FOLDS, check_collection_scope
from trajuq.experiment import run_fold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", nargs="+", type=Path, required=True)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", type=int, choices=FOLDS, nargs="+", default=list(FOLDS))
    parser.add_argument("--protocol", choices=["nested", "fixed", "both"], default="both")
    parser.add_argument("--budget-grid", action="store_true", help="Evaluate all 24 frozen configurations")
    parser.add_argument("--candidates", action="store_true",
                        help="Export held-out TriviaQA P025 candidate scores for Appendix I")
    parser.add_argument("--threads", type=int, default=1)
    a = parser.parse_args()
    protocols = ["nested", "fixed"] if a.protocol == "both" else [a.protocol]
    if a.budget_grid and "fixed" not in protocols:
        parser.error("--budget-grid requires the fixed protocol")
    if len(a.folds) != len(set(a.folds)) or a.threads < 1:
        parser.error("Choose distinct folds and positive threads")
    nodes = [Node(path, a.questions) for path in a.nodes]
    if len({(n.model, n.dataset) for n in nodes}) != len(nodes):
        parser.error("Duplicate model/task")
    check_collection_scope(nodes)
    if a.candidates and ("fixed" not in protocols or not any(n.dataset == "triviaqa" for n in nodes)
                         or nodes[0].meta.get("is_smoke")):
        parser.error("--candidates needs the fixed protocol and a real TriviaQA node")
    candidate_rows = [] if a.candidates else None
    a.out.mkdir(parents=True, exist_ok=False)
    info = dict(pool_weighting=POOL_WEIGHTING, collection_protocol=nodes[0].meta.get("collection_protocol"),
                folds=a.folds, protocols=protocols, budget_grid=a.budget_grid, candidates=a.candidates,
                is_smoke=bool(nodes[0].meta.get("is_smoke")),
                nodes=[dict(model=n.model, dataset=n.dataset, rows=len(n.rows),
                            run_id=n.meta.get("run_id"), collection_id=n.meta.get("collection_id"))
                       for n in nodes])
    (a.out / "run.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    with threadpool_limits(limits=a.threads):
        for j, outer in enumerate(a.folds):
            print("Outer fold", outer, "nodes", len(nodes), flush=True)
            p, tuning = run_fold(nodes, outer, protocols, sweep=a.budget_grid, candidate_rows=candidate_rows)
            for name, frame in (("predictions", p), ("tuning", tuning)):
                frame.to_csv(a.out / (name + ".csv"), index=False, mode="a", header=j == 0)
    if a.candidates:
        exported = pd.concat(candidate_rows, ignore_index=True)
        if exported.entropy.isna().any():
            # Older nodes may lack generation-processed entropy. Never substitute NLL.
            print("Omitting GUARD-style scores: incomplete processed token entropy")
            exported = exported.drop(columns="entropy")
        exported.to_csv(a.out / "candidates.csv", index=False)
    (a.out / "COMPLETE").write_text("All requested folds finished.\n", encoding="utf8")


if __name__ == "__main__":
    main()

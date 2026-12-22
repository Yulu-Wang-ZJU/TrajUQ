"""Compute Table 2 reference comparators using the same grouped folds as the readouts."""
import argparse
import json
from pathlib import Path
import pandas as pd
from threadpoolctl import threadpool_limits

from trajuq.baselines.features import CPU_METHODS, NLI_METHODS, NAMES, LocalNLI, extract
from trajuq.baselines.fit import run_fold
from trajuq.scoring import POOL_WEIGHTING
from trajuq.crossfit import Node, DEFAULT_QUESTIONS, check_collection_scope


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nodes", type=Path, nargs="+", required=True, help="one directory per model/task")
    p.add_argument("--out", type=Path, required=True, help="fresh output directory")
    p.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    p.add_argument("--folds", nargs="+", type=int, choices=range(5), default=list(range(5)))
    p.add_argument("--methods", nargs="+", choices=list(NAMES), default=list(CPU_METHODS))
    p.add_argument("--nli-model", type=Path, help="local DeBERTa-v2-xlarge-mnli directory")
    p.add_argument("--device", default="cpu", help="NLI device, e.g. cuda:0")
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new output directory")
    if len(set(args.methods)) != len(args.methods) or len(set(args.folds)) != len(args.folds):
        p.error("Duplicate method or outer fold")
    nodes = [Node(path, args.questions) for path in args.nodes]
    check_collection_scope(nodes)
    if len(set((x.model, x.dataset) for x in nodes)) != len(nodes):
        p.error("Expected unique model/task nodes")
    nli = None
    if set(args.methods).intersection(NLI_METHODS):
        if not args.nli_model or not args.nli_model.is_dir():
            p.error("These methods require --nli-model pointing to a local checkpoint")
        nli = LocalNLI(args.nli_model, args.device)
    with threadpool_limits(limits=1):
        features = [extract(n, args.methods, args.questions, nli) for n in nodes]
        predictions, choices = [], {}
        for outer in args.folds:
            output, choices[outer] = run_fold(nodes, features, args.methods, outer)
            predictions.append(output)
    result = pd.concat(predictions, ignore_index=True)
    info = {"pool_weighting": POOL_WEIGHTING, "methods": args.methods, "folds": args.folds,
            "collection_protocol": nodes[0].meta.get("collection_protocol"),
            "nodes": [{"model": n.model, "dataset": n.dataset,
                       "run_id": n.meta.get("run_id"), "collection_id": n.meta.get("collection_id"),
                       "is_smoke": bool(n.meta.get("is_smoke", False))} for n in nodes],
            "calibration": choices}
    args.out.mkdir(parents=True, exist_ok=False)
    result.to_csv(args.out / "predictions.csv", index=False)
    (args.out / "selection.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    print(f"Saved {len(result)} out-of-fold predictions from {len(nodes)} model/task node(s)")


if __name__ == "__main__":
    main()

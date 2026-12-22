"""Appendix J.4. Transfer Qwen2.5-7B readouts to each held-out QA task."""
import argparse
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from trajuq.appendix_transfer import run_transfer
from trajuq.crossfit import Node, check_collection_scope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=Path, nargs=3, required=True,
                        help="Three completed Qwen2.5-7B collection directories, one per task")
    parser.add_argument("--out", type=Path, required=True, help="New report directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output directory")
    nodes = [Node(path) for path in args.nodes]
    check_collection_scope(nodes)
    with threadpool_limits(limits=1):
        reports, predictions, tuning = zip(*run_transfer(nodes))
    scope = {
        "checkpoint": nodes[0].meta["config"]["hf_model_id"],
        "revision": nodes[0].meta["config"]["model_revision"],
        "collections": {n.dataset: n.meta.get("run_id") for n in nodes},
        "collection_ids": {n.dataset: n.meta.get("collection_id") for n in nodes},
        "collection_protocol": nodes[0].meta.get("collection_protocol") or "unversioned",
        "evaluation": "leave one task out",
        "source_groups": "outer_fold of each source question",
        "depths": [16, 64], "branches": 10,
        "bootstrap": {"unit": "target question", "draws": 2000, "seed": 20260815,
                      "interval": "paired 95% percentile"},
    }
    args.out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(reports).assign(collection_protocol=scope["collection_protocol"]).to_csv(
        args.out / "transfer.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(args.out / "predictions.csv", index=False)
    pd.concat(tuning, ignore_index=True).to_csv(args.out / "tuning.csv", index=False)
    (args.out / "run.json").write_text(json.dumps(scope, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

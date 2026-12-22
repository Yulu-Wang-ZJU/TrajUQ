"""Compare MATH-500 readouts by generator and scorer (Appendix J.1 and J.2)."""
import argparse
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from trajuq.appendix_math import CALIBRATORS, SCORERS, MathInputs, compare


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", nargs="+", type=Path, required=True,
                   help="One directory per MATH-500 generator")
    p.add_argument("--protocol", choices=("fixed", "nested"), required=True,
                   help="Use the same training-side search budget for every scorer")
    p.add_argument("--scorers", nargs="+", choices=SCORERS, default=["probe"])
    p.add_argument("--calibration", choices=tuple(CALIBRATORS),
                   help="Training-only probability map for the PRM scorers")
    p.add_argument("--out", type=Path, required=True, help="New report directory")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a new output directory")
    if "probe" not in a.scorers or len(set(a.scorers)) != len(a.scorers):
        p.error("Include probe and request each scorer once")
    if len(a.scorers) > 1 and not a.calibration:
        p.error("Select --calibration for the PRM comparison")
    nodes = [MathInputs(path) for path in a.inputs]
    if len({n.model for n in nodes}) != len(nodes):
        p.error("Supply a single directory per generator")
    if any(set(n.rows.question) != set(nodes[0].rows.question) for n in nodes):
        p.error("Use the same MATH-500 question IDs across generators")

    a.out.mkdir(parents=True)
    with threadpool_limits(limits=1):
        results = [compare(node, a.scorers, a.protocol, a.calibration) for node in nodes]
    predictions, tuning, summary = (pd.concat(group, ignore_index=True) for group in zip(*results))
    predictions.to_csv(a.out / "predictions.csv", index=False)
    tuning.to_csv(a.out / "tuning.csv", index=False)
    summary.loc[summary.scorer.eq("probe")].to_csv(a.out / "math.csv", index=False)
    if len(a.scorers) > 1:
        summary.loc[summary.trajuq_K.eq(10)].to_csv(a.out / "scorers.csv", index=False)
    scope = {node.model: {s: node.meta[s + "_scope"] for s in a.scorers if s != "probe"}
             for node in nodes}
    meta = dict(dataset="math500", models=[n.model for n in nodes], scorers=a.scorers,
                protocol=a.protocol, calibration=a.calibration, prm_scope=scope,
                paired_draws=2000, seed=20260815, interval="95% question percentile",
                outer_folds=5, inner_folds=5, depths=[16, 64], fit_branches=10)
    (a.out / "run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

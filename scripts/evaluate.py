"""Score a completed one-fold prediction file using separate test outcomes."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from trajuq.metrics import brier
from trajuq.scoring import auc


def evaluate(predictions, outcomes):
    p = pd.read_csv(predictions)
    y = pd.read_csv(outcomes)
    frame = p.merge(y, on=["question", "position"], validate="one_to_one", how="outer", indicator=True)
    if len(frame) != 180 or not frame["_merge"].eq("both").all():
        raise ValueError("Expected one complete held-out example fold")
    frozen = "fit_branches" in p
    if frozen:
        columns = ("M_k10", "T_k10", "M_k2", "T_k2")
        if not p.fit_branches.eq(10).all() or not set(columns) <= set(p):
            raise ValueError("Expected both query widths from the ten-branch fits")
        print("Single-fold demonstration, frozen at ten branches, alpha=1")
    else:
        columns = ("M", "T")
        if not p.K.isin([2, 10]).all() or p.K.nunique() != 1:
            raise ValueError("Expected one width for the refitted example")
    if not (frame["count"].eq(10) & frame.failures.between(0, 10)).all():
        raise ValueError("Invalid test counts")
    table = frame.assign(family="Qwen2.5", scale="7b", dataset="strategyqa",
                         prefix_name=frame.position, question_weight=1.0, C=frame.failures, K=frame["count"])
    losses = {}
    for arm in columns:
        q = frame[arm].to_numpy()
        if not np.all(np.isfinite(q) & (q >= 0) & (q <= 1)):
            raise ValueError("Invalid prediction")
        loss = brier(q, frame.failures, frame["count"])
        losses[arm] = loss
        print(f"{arm}   Brier {np.mean(loss):.6f}   stratified AUROC {auc(table, q):.6f}")
    if frozen:
        delta = np.mean(losses["T_k2"] - losses["M_k10"])
        print(f"Paired Brier difference T(2) minus M(10) {delta:+.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=Path(__file__).resolve().parents[1] / "examples/test_labels.csv")
    args = parser.parse_args()
    evaluate(args.predictions, args.labels)

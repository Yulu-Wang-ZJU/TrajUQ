"""CPU example. Fit on one outer training fold and write held-out risks."""
import argparse
import csv
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from trajuq.readout import Readout

DATA = Path(__file__).resolve().parents[1] / "examples"


def read_scores(path):
    with np.load(path, allow_pickle=False) as z:
        keys = list(zip(z["question"].tolist(), z["position"].tolist()))
        scores = z["scores"]
    if len(set(keys)) != len(keys) or scores.shape != (len(keys), 10, 2):
        raise ValueError("Expected unique question/position rows with 10 paired scores")
    if not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1)):
        raise ValueError("Invalid branch risk")
    return keys, scores


def predict(train_path, train_labels, test_path, branches, *, frozen=False):
    """Fit once per arm. Frozen mode changes only the held-out branch slice."""
    if branches not in (2, 10) or (frozen and branches != 10):
        raise ValueError("Frozen queries require a ten-branch training fit")
    a, train = read_scores(train_path)
    b, test = read_scores(test_path)
    if {q for q, _ in a} & {q for q, _ in b}:
        raise ValueError("Train and test questions overlap")
    with train_labels.open(encoding="utf8") as f:
        labels = list(csv.DictReader(f))
    if [(row["question"], row["position"]) for row in labels] != a:
        raise ValueError("Training labels out of order")
    y = np.array([int(r["failures"]) / int(r["count"]) for r in labels])
    if not np.all((y >= 0) & (y <= 1)):
        raise ValueError("Invalid label fractions")
    risks = {}
    with threadpool_limits(limits=1):
        for arm in ("M", "T"):
            # Fixed parameters for a quick check. No tuning on the test fold.
            model = Readout(arm, (1.0, 0.01))
            model.fit(train[:, :branches], y, np.ones_like(y))
            if frozen:
                for k in (10, 2):
                    risks[f"{arm}_k{k}"] = model.predict(test[:, :k])
            else:
                risks[arm] = model.predict(test[:, :branches])
    return b, risks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--branches", type=int, choices=(2, 10), default=2,
                      help="Fit and query at one width (default 2)")
    mode.add_argument("--frozen", action="store_true",
                      help="Fit at ten branches and query the same fits at ten and two")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    width = 10 if args.frozen else args.branches
    keys, pred = predict(args.data / "train_scores.npz", args.data / "train_labels.csv",
                         args.data / "test_scores.npz", width, frozen=args.frozen)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question", "position", "fit_branches" if args.frozen else "K", *pred])
        for (q, pos), *values in zip(keys, *pred.values(), strict=True):
            w.writerow([q, pos, width, *values])
    print("Predictions written:", len(keys))

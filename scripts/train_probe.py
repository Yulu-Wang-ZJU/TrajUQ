"""Train one probe from a training-only file and score unseen hidden states."""
import argparse
from pathlib import Path
import numpy as np
from trajuq.probe import fit_probe


def score(train_path, query_path):
    with np.load(train_path, allow_pickle=False) as z:
        states, labels, weights = z["states"], z["failure"], z["weight"]
        train_keys = z["question"]
    with np.load(query_path, allow_pickle=False) as z:
        if set(z.files) != {"states", "question"}:
            raise ValueError("Query inputs must contain only states and question IDs")
        query, query_keys = z["states"], z["question"]
    if len(train_keys) != len(states) or len(query_keys) != len(query):
        raise ValueError("Question IDs must align with the rows of hidden states")
    if set(train_keys) & set(query_keys):
        raise ValueError("Questions overlap between training and query sets")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Probe outcomes must be binary")
    probe = fit_probe(states, labels, weights, target_name="branch_failure")
    return probe.predict_probability(query)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "query", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    predictions = score(args.train, args.query)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        np.save(f, predictions, allow_pickle=False)

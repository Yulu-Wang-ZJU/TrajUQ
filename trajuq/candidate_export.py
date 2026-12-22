"""Export the Appendix I candidate pool while the fixed outer fit is in scope."""
import json

import numpy as np
import pandas as pd

from .baselines.fit import current_probe
from .collection.node import branch_ids
from .crossfit import DEPTHS


def _responses(node, indices):
    # The state and failure arrays use slot order. Numeric IDs are for tie breaks.
    slots = branch_ids()
    selected = set(indices)
    result = []
    with (node.path / "responses.jsonl").open(encoding="utf8") as stream:
        for i, line in enumerate(stream):
            if i not in selected:
                continue
            row = json.loads(line)
            key = (row["question"], row["position"])
            if key != (node.rows.at[i, "question"], "P025"):
                raise ValueError("Candidate and state row identities disagree")
            records = row["feature_responses"]
            if [int(r["branch_id"]) for r in records] != slots[key]:
                raise ValueError("Candidate order differs from feature A state slots")
            result.extend(records)
    if len(result) != len(indices) * 10:
        raise ValueError("Incomplete held-out candidate pool")
    return result


def export_fold(fold, readout, scores, train_labels):
    """Score all candidates at all checkpoints before attaching correctness fields."""
    node = fold.node
    mask = node.rows.loc[fold.test, "position"].eq("P025").to_numpy()
    ids = fold.test[mask]
    if not len(ids):
        raise ValueError("Missing held-out P025 states")
    pools = scores[mask]
    states = node.array("states", (len(node.rows), 10, len(DEPTHS), None))[ids]
    current = current_probe(fold, train_labels, query_states=states.reshape(-1, states.shape[-1]))
    current = current.reshape(len(ids), 10, len(DEPTHS))
    rankings = []
    for j, h in enumerate(DEPTHS):
        pair = pools[:, :, [DEPTHS.index(min(16, h)), j]]
        rankings.append(readout.rank_candidates(pair))

    # These labels describe the ten saved answers, distinct from the independent
    # label pool used for prefix-risk evaluation. They never enter ranking.
    records = _responses(node, ids)
    failures = node.array("branch_failure", (len(node.rows), 10))[ids]
    base = pd.DataFrame({
        "model": node.model, "dataset": node.dataset, "outer_fold": fold.outer,
        "question": np.repeat(node.rows.loc[ids, "question"].to_numpy(), 10),
        "position": "P025", "branch_id": [int(r["branch_id"]) for r in records],
        "answer": [r["normalized_answer"] for r in records],
        "failure": failures.reshape(-1),
        "entropy": [r.get("mean_token_entropy") for r in records],
    })
    return pd.concat([
        base.assign(H=h, probe=pools[:, :, j].reshape(-1), trajuq=rankings[j].reshape(-1),
                    current=current[:, :, j].reshape(-1))
        for j, h in enumerate(DEPTHS)
    ], ignore_index=True)

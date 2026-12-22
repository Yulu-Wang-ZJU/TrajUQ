"""Question-grouped cross-fitting. Each node is one model and one task."""
import json
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .probe import fit_probe

KEY = ["question", "position"]
FOLDS = range(5)
DEPTHS = (8, 16, 32, 64)
SCOPES = [()] + [(j,) for j in FOLDS] + list(combinations(FOLDS, 2))
DEFAULT_QUESTIONS = Path(__file__).resolve().parents[1] / "dataset/questions.jsonl"


def check_collection_scope(nodes):
    """Keep QA tasks on a single prefix definition, including pooled tuning."""
    if len({bool(n.meta.get("is_smoke")) for n in nodes}) != 1:
        raise ValueError("Do not pool smoke and model observations")
    if any(n.meta.get("boundary") != "strict" for n in nodes if not n.meta.get("is_smoke")):
        raise ValueError("Model experiments require strict pre-answer collection")
    versions = {n.meta.get("collection_protocol") for n in nodes}
    if len(versions) != 1 or not versions <= {None, "qa-b1-v1"}:
        raise ValueError("Do not combine different or unknown QA collection protocols")
    ids = [n.meta.get("collection_id") for n in nodes]
    if all(value is None for value in ids):
        warnings.warn("Legacy QA nodes lack collection_id. The same settings can produce "
                      "different observations. Use only the original matching outputs.",
                      UserWarning, stacklevel=2)
    elif any(value is None for value in ids):
        raise ValueError("Keep legacy nodes without collection_id separate from newer collections")
    elif any(not isinstance(value, str) or not value.strip() for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Each model/task node must have a distinct nonempty collection_id")
    if versions == {None} and not nodes[0].meta.get("is_smoke"):
        warnings.warn("Unversioned QA nodes. Prefix placement cannot be inferred from the "
                      "strict boundary flag alone. Keep these runs separate from qa-b1-v1.",
                      UserWarning, stacklevel=2)


class Node:
    def __init__(self, path, questions=DEFAULT_QUESTIONS):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text(encoding="utf8"))
        self.model = self.meta["model"]
        self.dataset = self.meta["dataset"]
        self.rows = pd.read_csv(self.path / "rows.csv", dtype=str)[KEY]
        if tuple(self.meta.get("horizons", DEPTHS)) != DEPTHS or self.meta.get("rows", len(self.rows)) != len(self.rows):
            raise ValueError("Unexpected horizon order or incomplete row index")
        if self.rows.empty or self.rows.isna().any().any() or self.rows.duplicated().any():
            raise ValueError(f"Empty or duplicate prefix keys in {self.path}")
        with Path(questions).open(encoding="utf-8-sig") as fp:
            subset = [q for q in map(json.loads, fp) if q["task"] == self.dataset]
        folds = {q["source_key"]: q["question_fold_ids"] for q in subset}
        if len(folds) != len(subset) or not set(self.rows.question) <= set(folds):
            raise ValueError("Duplicate or unknown question")
        records = [folds[q] for q in self.rows.question]
        self.rows["outer_fold"] = [r["outer_fold"] for r in records]
        for o in FOLDS:
            self.rows[f"inner{o}"] = [r["inner_fold_ids"][o] for r in records]
        if not self.rows.outer_fold.isin(FOLDS).all():
            raise ValueError("Unknown outer fold")

    def labels(self, ids=None, *, include_unparsed=False):
        """Return only requested prefix outcomes, preserving row order and index."""
        rows = self.rows if ids is None else self.rows.loc[ids]
        lab = pd.read_csv(self.path / "labels.csv", dtype={k: str for k in KEY})
        if lab.duplicated(KEY).any():
            raise ValueError("Repeated outcome keys")
        lab = lab.set_index(KEY).reindex(pd.MultiIndex.from_frame(rows[KEY]))
        lab.index = rows.index
        fields = ["failures", "count"]
        if include_unparsed:
            if "unparsed_count" not in lab:
                raise ValueError(f"{self.path}: --outcomes requires unparsed_count in labels.csv")
            fields.append("unparsed_count")
        vals = lab[fields]
        if (not np.isfinite(vals).all().all() or (vals % 1 != 0).any().any()
                or (vals["count"] <= 0).any() or (vals.failures < 0).any()
                or (vals.failures > vals["count"]).any()):
            raise ValueError("Missing or invalid requested outcomes")
        if include_unparsed and not vals.unparsed_count.between(0, vals.failures).all():
            raise ValueError("Unparsed counts must lie between zero and total failures")
        return vals.astype(int)

    def array(self, name, shape):
        a = np.load(self.path / (name + ".npy"), mmap_mode="r", allow_pickle=False)
        if a.ndim != len(shape) or any(s is not None and d != s for d, s in zip(a.shape, shape)):
            raise ValueError(f"{name} expected {shape}, found {a.shape}")
        return a


def masks(model, dimension):
    """The only excluded coordinate in the paper is Gemma 3 4B's 443."""
    key = model.lower().replace("-", "").replace("_", "").replace("/", "")
    if "gemma34b" in key:
        if dimension != 2560:
            raise ValueError("Expected 2560 coordinates for Gemma 3 4B")
        return np.arange(dimension) != 443
    return slice(None)


class Fold:
    def __init__(self, node, outer):
        self.node, self.outer = node, outer
        frame = node.rows
        self.inner = frame[f"inner{outer}"].to_numpy()
        self.test = np.flatnonzero(frame.outer_fold.to_numpy() == outer)
        self.train = np.flatnonzero(frame.outer_fold.to_numpy() != outer)
        if (not len(self.test) or set(self.inner[self.train]) != set(FOLDS)
                or not np.all(self.inner[self.test] == -1)):
            raise ValueError(f"Need outer test questions and five training groups in fold {outer}")
        self.weights = np.full(len(frame), 1 / 65)
        self.scores = {}

    def split(self, excluded):
        held = np.isin(self.inner[self.train], excluded)
        return self.train[~held], self.train[held] if excluded else self.test

    def bounds(self, h):
        return self.split(()) if h is None else self.split((h,))

    def set_scores(self, excluded, ids, values):
        """Assign predictions by explicit row ID and verify the exclusion scope."""
        expected = self.split(excluded)[1]
        order = np.argsort(ids)
        if not np.array_equal(ids[order], expected) or values.shape != (len(ids), 10, 4):
            raise ValueError("Probe cache is not aligned with the fold")
        if not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
            raise ValueError("Invalid branch risk")
        self.scores[excluded] = (expected, values[order])

    def fit_probes(self):
        rows = len(self.node.rows)
        states = self.node.array("states", (rows, 10, 4, None))
        labels = self.node.array("branch_failure", (rows, 10))
        use = slice(None) if self.node.meta.get("is_smoke") else masks(self.node.model, states.shape[3])
        # Use one H=64 fitted probe at all depths. Each training branch weighs 1/650.
        for excluded in SCOPES:
            train, query = self.split(excluded)
            matrix = states[train, :, -1, :].reshape(-1, states.shape[3])[:, use]
            target = labels[train].ravel()
            if not np.isin(target, [0, 1]).all():
                raise ValueError("Expected binary feature-branch outcomes")
            model = fit_probe(matrix, target, np.repeat(self.weights[train] / 10, 10),
                              target_name="branch_failure")
            del matrix
            out = np.empty((len(query), 10, 4))
            for i in range(0, len(query), 16):
                subset = query[i:i + 16]
                depths = [0, 1, 2, 3] if not excluded else [1, 3]
                for d in depths:
                    x = states[subset, :, d, :].reshape(-1, states.shape[3])[:, use]
                    out[i:i + len(subset), :, d] = model.predict_probability(x).reshape(-1, 10)
            if excluded:
                # Only depth indices 1,3 are used on calibration/training rows.
                out[:, :, [0, 2]] = 0
            self.set_scores(excluded, query, out)

    def views(self, h):
        train, valid = self.bounds(h)
        p = np.empty((len(train), 10, 2))
        for j in FOLDS:
            if j == h:
                continue
            # A row from j cannot use a probe fitted on j or the validation group h.
            scope = (j,) if h is None else tuple(sorted((j, h)))
            ids, values = self.scores[scope]
            mask = self.inner[train] == j
            p[mask] = values[np.searchsorted(ids, train[mask])][:, :, [1, 3]]
        ids, values = self.scores[() if h is None else (h,)]
        if not np.array_equal(ids, valid):
            raise ValueError("Wrong validation rows")
        return train, valid, p, values[:, :, [1, 3]]

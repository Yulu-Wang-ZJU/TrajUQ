"""Appendix J.4. Tune on two QA tasks and freeze the pipeline for the third."""

import numpy as np
import pandas as pd

from .appendix_qa import TASKS, check_qa_collection
from .crossfit import DEPTHS, FOLDS, KEY, SCOPES, Fold
from .experiment import GRID, inner_predictions, select_grid
from .metrics import brier
from .probe import fit_probe
from .readout import Readout
from .scoring import bootstrap, summarize


ARMS = ("M", "T")
MODEL = "Qwen2.5-7B"
SLOTS = [DEPTHS.index(h) for h in (16, 64)]


def _states(node):
    return node.array("states", (len(node.rows), 10, len(DEPTHS), None))


def _labels(node):
    labels = node.labels()
    if not labels["count"].eq(10).all():
        raise ValueError("Expected ten independent label continuations per prefix")
    return labels


class _SourcePool:
    """Only source nodes are permitted here. Keep the two required depths in memory."""

    def __init__(self, sources):
        self.groups = np.concatenate([node.rows.outer_fold.to_numpy() for node in sources])
        self.outcomes = pd.concat([_labels(node) for node in sources], ignore_index=True)
        self.branch_failure = np.concatenate([
            node.array("branch_failure", (len(node.rows), 10)) for node in sources
        ])
        if not np.isin(self.branch_failure, [0, 1]).all():
            raise ValueError("Feature branch outcomes must be binary")
        arrays = [_states(node) for node in sources]
        self.depths = [np.concatenate([a[:, :, slot, :] for a in arrays]) for slot in SLOTS]

    def labels(self, ids):
        return self.outcomes.loc[ids]


def _score_depth(probe, states, ids):
    x = states[ids].reshape(-1, states.shape[-1])
    return probe.predict_probability(x).reshape(len(ids), 10)


class _SourceFold(Fold):
    """Use the five published source groups for the inner exclusion machinery."""

    def __init__(self, pool):
        self.node = pool
        self.inner = pool.groups
        self.train = np.arange(len(self.inner))
        # The actual target is outside this object, including during final refitting.
        self.test = np.empty(0, dtype=int)
        self.weights = np.full(len(self.train), 1 / 65)
        self.scores = {}
        if set(self.inner) != set(FOLDS):
            raise ValueError("Need five question groups on the source tasks")

    def fit_probes(self):
        pool = self.node
        endpoint = pool.depths[-1]
        for excluded in SCOPES:
            train, query = self.split(excluded)
            probe = fit_probe(
                endpoint[train].reshape(-1, endpoint.shape[-1]),
                pool.branch_failure[train].ravel(),
                np.repeat(self.weights[train] / 10, 10),
                target_name="branch_failure",
            )
            # Fold.views expects the four standard slots. Only H16 and H64 are read.
            scores = np.zeros((len(query), 10, len(DEPTHS)))
            if excluded:
                for slot, states in zip(SLOTS, pool.depths):
                    scores[:, :, slot] = _score_depth(probe, states, query)
            else:
                final_probe = probe
            self.set_scores(excluded, query, scores)
        return final_probe


def fit_sources(sources):
    """Return a source-only probe, two trained readouts and their tuning traces."""
    if len(sources) != 2 or len({n.dataset for n in sources}) != 2:
        raise ValueError("Supply two distinct source tasks")
    fold = _SourceFold(_SourcePool(sources))
    probe = fold.fit_probes()
    oof = inner_predictions(fold, ARMS, GRID)
    tuning = select_grid(oof, ARMS, GRID)
    train, _, scores, _ = fold.views(None)
    lab = fold.node.labels(train)
    counts = lab["count"].to_numpy()
    y = lab.failures.to_numpy() / counts
    weights = fold.weights[train] * counts
    del fold  # Release pooled hidden states before building the full kernel.
    readers = {}
    for row in tuning.loc[tuning.selected].itertuples():
        reader = Readout(row.arm, (row.beta, row.lam))
        reader.fit(scores, y, weights)
        reader.alpha = row.alpha
        readers[row.arm] = reader
    return probe, readers, tuning


def predict_target(target, probe, readers):
    """Apply frozen source transformations to held-out states without target labels."""
    states = _states(target)
    ids = np.arange(len(target.rows))
    scores = np.stack([_score_depth(probe, states[:, :, d], ids) for d in SLOTS], axis=-1)
    pred = target.rows[KEY].assign(dataset=target.dataset, model=target.model, K=10, H=64)
    for arm in ARMS:
        pred[arm] = readers[arm].predict(scores)
    return pred


def evaluate_target(pred, labels):
    """Aggregate Bernoulli Brier scores and paired differences by original question."""
    losses = {
        arm: brier(pred[arm].to_numpy(), labels.failures.to_numpy(), labels["count"].to_numpy())
        for arm in ARMS
    }
    weights = 1.0 / pred.groupby("question").question.transform("size").to_numpy()
    ix, mult = bootstrap(pred.assign(cluster_id=pred.question))
    delta = summarize(losses["T"] - losses["M"], weights, ix, mult)
    return dict(questions=pred.question.nunique(), prefixes=len(pred),
                brier_M=np.average(losses["M"], weights=weights),
                brier_T=np.average(losses["T"], weights=weights),
                T_minus_M=delta["value"], ci_low=delta["ci_low"], ci_high=delta["ci_high"])


def run_transfer(nodes):
    """Hold out a whole task on each rotation, with a fresh source-only fit."""
    by_task = {node.dataset: node for node in nodes}
    if len(nodes) != 3 or set(by_task) != set(TASKS):
        raise ValueError("Provide one node each for MMLU-Pro, StrategyQA and TriviaQA")
    for node in nodes:
        check_qa_collection(node)
        if node.model != MODEL:
            raise ValueError("Use the Qwen2.5-7B-Instruct checkpoint")

    for held in TASKS:
        target = by_task[held]
        sources = [by_task[t] for t in TASKS if t != held]
        source_names = "+".join(s.dataset for s in sources)
        probe, readers, tuning = fit_sources(sources)
        pred = predict_target(target, probe, readers)
        del probe, readers
        # The held-out independent counts first enter at evaluation.
        metrics = evaluate_target(pred, _labels(target))
        yield (dict(model=MODEL, target=held, sources=source_names, K=10, H=64, **metrics),
               pred.assign(sources=source_names),
               tuning.assign(target=held, sources=source_names))

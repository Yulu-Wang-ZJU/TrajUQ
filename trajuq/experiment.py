"""Fit node-local models and pool inner out-of-fold predictions across nodes."""
import copy
from itertools import product

import numpy as np
import pandas as pd

from .crossfit import KEY, FOLDS, Fold, DEPTHS
from .readout import Geometry, Readout, candidates
from .scoring import question_weights

GRID = tuple(candidates("T"))
ARMS = ("M", "U", "M2", "L", "T")
BUDGETS = tuple(product((1, 2, 4, 5, 8, 10), DEPTHS))


def geometries(p, arms):
    dist = None
    for arm in arms:
        if arm in ("T", "U") and dist is not None:
            # Share training distances but never the final kernel matrices.
            geom = copy.copy(dist)
            geom.arm = arm
            geom._train_kernels = {}
            geom._query_kernels = {}
            geom._query_key = None
        else:
            geom = Geometry(p, arm)
            if arm in ("T", "U"):
                dist = geom
        yield arm, geom


def inner_predictions(fold, arms, grid):
    result = []
    labels = fold.node.labels(fold.train)
    for h in FOLDS:
        train, valid, p, v = fold.views(h)
        lab = labels.loc[train]
        w = fold.weights[train] * lab["count"].to_numpy()
        y = lab.failures.to_numpy() / lab["count"].to_numpy()
        vl = labels.loc[valid]
        block = {"target": vl.failures.to_numpy() / vl["count"].to_numpy(),
                 "weight": fold.weights[valid], "O": v[:, :, -1].mean(1),
                 "constant": np.full(len(v), np.average(y, weights=w))}
        for arm, geo in geometries(p, arms):
            for ci, params in enumerate(grid):
                reader = Readout(arm, params).fit(p, y, w, geo)
                block[f"{arm}_{ci}"] = reader.raw(v)
        result.append(pd.DataFrame(block, index=valid))
    frame = pd.concat(result).sort_index()
    if not np.array_equal(frame.index, fold.train):
        raise ValueError("Training prefixes must each have exactly one inner prediction")
    return frame


def pool_qa_predictions(folds, blocks):
    """Pool only inner validation rows, balancing by the supplied question support."""
    parts = []
    for fold, block in zip(folds, blocks, strict=True):
        if not np.array_equal(block.index, fold.train):
            raise ValueError("Each inner prediction must match one outer-training row")
        keys = fold.node.rows.loc[block.index, "question"].to_numpy()
        parts.append(block.assign(dataset=fold.node.dataset, question=keys))
    pooled = pd.concat(parts, ignore_index=True)
    # Keep the node-local probe and regression weights unchanged. Only the
    # shared tuning objective depends on how many nodes cover each question.
    pooled["weight"] = question_weights(pooled)
    return pooled


def select_grid(oof, arms, grid):
    """One choice per outer fold and readout across all input nodes."""
    out = []
    for arm in arms:
        base = oof["constant" if arm == "U" else "O"].to_numpy()
        y, w = oof.target.to_numpy(), oof.weight.to_numpy()
        candidates = []
        for i, (beta, lam) in enumerate(grid):
            d = oof[f"{arm}_{i}"].to_numpy() - base
            den = np.sum(w * d * d)
            alpha = float(np.clip(np.sum(w*d*(y-base))/den, 0, 1)) if den else 0.
            loss = float(np.average((base + alpha*d - y)**2, weights=w))
            if not np.isfinite(loss):
                raise ValueError("Nonfinite selection loss")
            pref = (i != 0, -lam, abs(np.log(beta)), beta)
            row = dict(arm=arm, candidate=i, beta=beta, lam=lam, alpha=alpha,
                       oof_mse=loss, n_oof=len(oof), selected=False)
            out.append(row)
            candidates.append((loss, pref, row))
        # Resolve ties against the true minimum, independent of traversal order.
        minimum = min(loss for loss, _, _ in candidates)
        tied = [item for item in candidates if item[0] <= minimum + 1e-12]
        best = min(tied, key=lambda item: item[1])
        best[2]["selected"] = True
    return pd.DataFrame(out)


def query_scores(scores, k, horizon):
    return scores[:, :k, [DEPTHS.index(min(horizon, 16)), DEPTHS.index(horizon)]]


def predict_outer(fold, choices, protocols, sweep, candidate_rows=None):
    train, test, p, _ = fold.views(None)
    node = fold.node
    lab = node.labels(train)
    y = lab.failures.to_numpy() / lab["count"].to_numpy()
    w = fold.weights[train] * lab["count"].to_numpy()
    table = node.rows.loc[test, KEY + ["outer_fold"]].copy()
    table["model"], table["dataset"] = node.model, node.dataset
    scores = fold.scores[()][1]
    lengths = None
    if (node.path / "raw_lengths.npy").is_file():
        lengths = node.array("raw_lengths", (len(node.rows), 10))[test]
        if not np.isfinite(lengths).all() or (lengths < 0).any():
            raise ValueError("Invalid generated lengths")
    result = []
    for arm, geo in geometries(p, choices.arm.unique()):
        rows = choices[choices.arm == arm]
        for protocol in protocols:
            if protocol == "fixed" and arm not in ("M", "T"):
                continue
            chosen = rows[rows.selected] if protocol == "nested" else rows[rows.candidate == 0]
            c = chosen.iloc[0]
            model = Readout(arm, (c.beta, c.lam)).fit(p, y, w, geo)
            model.alpha = c.alpha
            if (candidate_rows is not None and node.dataset == "triviaqa"
                    and protocol == "fixed" and arm == "T"):
                from .candidate_export import export_fold
                candidate_rows.append(export_fold(fold, model, scores, lab))
            for k, h in BUDGETS if sweep and protocol == "fixed" else [(10, 64)]:
                pred = model.predict(query_scores(scores, k, h))
                row = table.assign(protocol=protocol, arm=arm, K=k, H=h, prediction=pred)
                if lengths is not None:
                    row["tokens"] = np.minimum(lengths[:, :k], h).sum(1)
                result.append(row)
    return pd.concat(result, ignore_index=True)


def run_fold(nodes, outer, protocols, sweep=False, provider=None, candidate_rows=None):
    """Pool training-side predictions for tuning. Optional candidate outcomes are for reporting only."""
    arms, grid = (ARMS, GRID) if "nested" in protocols else (("M", "T"), GRID[:1])
    folds, blocks = [], []
    for node in nodes:
        fold = Fold(node, outer)
        if provider is None:
            fold.fit_probes()
        else:
            provider(fold)
        blocks.append(inner_predictions(fold, arms, grid))
        # Pair-excluded scores are needed only for the inner stage.
        fold.scores = {scope: v for scope, v in fold.scores.items() if len(scope) < 2}
        folds.append(fold)
    choices = select_grid(pool_qa_predictions(folds, blocks), arms, grid)
    choices["outer_fold"] = outer
    choices["used_fixed"] = ("fixed" in protocols) & choices.arm.isin(["M", "T"]) & choices.candidate.eq(0)
    choices["used_nested"] = ("nested" in protocols) & choices.selected
    outputs = [predict_outer(fold, choices, protocols, sweep, candidate_rows) for fold in folds]
    return pd.concat(outputs, ignore_index=True), choices

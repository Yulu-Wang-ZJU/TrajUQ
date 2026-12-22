"""Appendix J.3, J.5 and J.6. Matched, separately tuned QA readouts."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .crossfit import FOLDS, KEY, Fold
from .experiment import inner_predictions, pool_qa_predictions, select_grid
from .metrics import brier
from .readout import Readout, candidates


TASKS = ("mmlu_pro", "strategyqa", "triviaqa")
SITES = {"P010", "P025", "P050", "P075", "P090"}


def check_qa_collection(node):
    """Check the QA collection design without consulting held-out outcomes."""
    if node.dataset not in TASKS or node.meta.get("is_smoke") or node.meta.get("boundary") != "strict":
        raise ValueError("Appendix J requires strict QA model collections")
    configs = Path(__file__).resolve().parents[1] / "configs"
    expected = {}
    for path in configs.glob("*.json"):
        family, size = path.stem.rsplit("_", 1)
        expected[family + "-" + size.upper()] = path
    if node.model not in expected:
        raise ValueError(f"Unknown QA checkpoint {node.model}")
    reference = json.loads(expected[node.model].read_text(encoding="utf8"))
    supplied = node.meta["config"]
    for key in ("hf_model_id", "model_revision", "prefix_fractions", "feature_continuations",
                "label_continuations", "horizons"):
        if supplied.get(key) != reference[key]:
            raise ValueError(f"Unexpected {key} for {node.model} on {node.dataset}")
    groups = node.rows.groupby("question")
    if (groups.ngroups != 180 or not node.rows.position.isin(SITES).all()
            or not groups.position.nunique().eq(len(SITES)).all()
            or not groups.outer_fold.nunique().eq(1).all()
            or not groups.outer_fold.first().value_counts().reindex(FOLDS).eq(36).all()):
        raise ValueError("Expected 36 questions per outer fold and five positions per question")


@dataclass(frozen=True)
class Comparison:
    experiment: str
    branches: int
    arm: str
    search: str = "original"


def comparisons(experiment):
    if experiment == "kernel":
        return [Comparison(experiment, k, arm) for k in (2, 10)
                for arm in ("L", "T", "L_linear", "T_linear")]
    if experiment == "supervised":
        return [Comparison(experiment, k, arm) for k in (2, 10)
                for arm in ("L", "MLP", "GBDT", "T")]
    if experiment == "bandwidth":
        return [Comparison(experiment, 10, arm, grid) for arm in ("M", "L", "T")
                for grid in ("original", "expanded")]
    raise ValueError(f"Unknown comparison {experiment}")


class Width:
    """Apply the same branch restriction to both sides of every inner split."""
    def __init__(self, fold, k):
        self.fold, self.k = fold, k
        self.node, self.train, self.weights = fold.node, fold.train, fold.weights

    def views(self, h):
        train, held, p, v = self.fold.views(h)
        return train, held, p[:, :self.k], v[:, :self.k]


def _supervised_oof(view, arm, grid):
    labels = view.node.labels(view.train)
    blocks = []
    for h in FOLDS:
        train, held, p, v = view.views(h)
        lab, valid = labels.loc[train], labels.loc[held]
        y = (lab.failures / lab["count"]).to_numpy()
        w = view.weights[train] * lab["count"].to_numpy()
        block = dict(O=v[:, :, -1].mean(axis=1), weight=view.weights[held],
                     target=(valid.failures / valid["count"]).to_numpy())
        for i, params in enumerate(grid):
            model = Readout(arm, params).fit(p, y, w)
            block[f"{arm}_{i}"] = model.raw(v)
        blocks.append(pd.DataFrame(block, index=held))
    return pd.concat(blocks).sort_index()


def _select_supervised(oof, arm, grid):
    # Blend each validation prediction toward its observed endpoint mean.
    # Exact ties use candidate order. Neither parameter here is a bandwidth.
    w, o, y = (oof[col].to_numpy() for col in ("weight", "O", "target"))
    rows = []
    for i, (size, penalty) in enumerate(grid):
        d = oof[f"{arm}_{i}"].to_numpy() - o
        den = np.sum(w * d * d)
        alpha = float(np.clip(np.sum(w * d * (y - o)) / den, 0, 1)) if den else 0.
        mse = float(np.average((o + alpha * d - y) ** 2, weights=w))
        if not np.isfinite(mse):
            raise ValueError("Nonfinite inner loss")
        rows.append(dict(arm=arm, candidate=i, size=size, penalty=penalty,
                         alpha=alpha, oof_mse=mse, n_oof=len(oof), selected=False))
    min(rows, key=lambda x: x["oof_mse"])["selected"] = True
    return pd.DataFrame(rows)


def _fit_outer(view, arm, params, alpha):
    train, held, p, v = view.views(None)
    node = view.node
    lab = node.labels(train)
    y = (lab.failures / lab["count"]).to_numpy()
    w = view.weights[train] * lab["count"].to_numpy()
    model = Readout(arm, params).fit(p, y, w)
    model.alpha = alpha
    pred = model.predict(v)
    keys = node.rows.loc[held, KEY + ["outer_fold"]]
    return keys.assign(model=node.model, dataset=node.dataset, prediction=pred)


def fit_outer_fold(nodes, outer, experiment):
    """Share probe scores across controls. Tune only on inner training-side predictions."""
    folds = [Fold(node, outer) for node in nodes]
    for fold in folds:
        fold.fit_probes()
    requests = comparisons(experiment)
    outputs, tuning = [], []
    for k, arm in dict.fromkeys((r.branches, r.arm) for r in requests):
        views = [Width(f, k) for f in folds]
        supervised = arm in ("MLP", "GBDT")
        largest = candidates(arm, wide=experiment == "bandwidth")
        blocks = [_supervised_oof(v, arm, largest) if supervised
                  else inner_predictions(v, (arm,), largest) for v in views]
        oof = pool_qa_predictions(folds, blocks)
        for req in requests:
            if (req.branches, req.arm) != (k, arm):
                continue
            grid = candidates(arm, wide=req.search == "expanded")
            # J.6 reuses the common nine inner predictions, then reselects alpha
            # and the winning setting separately within each search space.
            if largest[:len(grid)] != grid:
                raise ValueError("Original grid must prefix the expanded grid")
            table = (_select_supervised(oof, arm, grid) if supervised
                     else select_grid(oof, (arm,), grid))
            if experiment == "kernel":
                # J.3 shares the mean-kernel form. Beta is selected per arm.
                table = table.assign(
                    mean_beta=table.beta,
                    outer_beta=np.nan if arm.endswith("_linear") else table.beta,
                    point_beta=1.0 if arm.startswith("T") else np.nan,
                )
            best = table.loc[table.selected].iloc[0]
            # A separately refitted K=2 row must never look like a frozen K=10 query.
            metadata = dict(experiment=experiment, K=k, H=64, search=req.search,
                            protocol=f"appendix_{experiment}_{req.search}")
            tuning.append(table.assign(outer_fold=outer, **metadata))
            for v in views:
                result = _fit_outer(v, arm, grid[int(best.candidate)], float(best.alpha))
                outputs.append(result.assign(arm=arm, **metadata))
    return pd.concat(outputs, ignore_index=True), pd.concat(tuning, ignore_index=True)


def evaluate_questions(nodes, predictions):
    """Attach held-out outcomes after prediction and average within each question."""
    target = []
    for node in nodes:
        lab = node.labels()
        if not lab["count"].eq(10).all():
            raise ValueError("QA requires ten independent label continuations per prefix")
        target.append(node.rows[KEY + ["outer_fold"]].assign(
            model=node.model, dataset=node.dataset, C=lab.failures, n=lab["count"]))
    keys = ["model", "dataset", *KEY, "outer_fold"]
    methods = ["experiment", "K", "H", "search", "arm"]
    truth = pd.concat(target, ignore_index=True)
    scored = predictions.merge(truth, on=keys, how="left", validate="many_to_one")
    if (scored.duplicated(keys + methods).any() or scored.C.isna().any()
            or not scored.groupby(methods).size().eq(len(truth)).all()):
        raise ValueError("Comparisons require matching held-out prefix records")
    scored["brier"] = brier(scored.prediction, scored.C, scored.n)
    per_q = scored.groupby(methods + ["dataset", "question"], as_index=False).brier.mean()
    result = per_q.groupby(methods, as_index=False).agg(brier=("brier", "mean"),
                                                        questions=("question", "size"))
    result["nodes"] = len(nodes)
    result["prefixes"] = len(truth)
    return result

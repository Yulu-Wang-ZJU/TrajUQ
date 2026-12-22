"""Question-grouped MATH-500 readouts for Appendix J.1 and J.2."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines.calibration_runtime import fit_calibrator, predict_probability, probability_to_score
from .crossfit import FOLDS, SCOPES, Fold
from .experiment import GRID, inner_predictions, select_grid
from .metrics import brier
from .probe import fit_probe
from .readout import Readout
from .scoring import bootstrap, summarize

MODELS = ("Qwen/Qwen3.8-27B", "google/gemma-4-E4B-it")
FOLD_KEYS = ["outer_fold", *[f"inner{o}" for o in FOLDS]]
CALIBRATORS = {"temperature": "Temperature", "platt": "positive-slope Platt"}
ARMS = ("M", "T")
SCORERS = ("probe", "scalar", "condot")


def validate_math_folds(records):
    """Check the same question splits in prefix records and collected rows."""
    rows = pd.DataFrame(records, columns=FOLD_KEYS)
    if not all(pd.api.types.is_integer_dtype(dtype) for dtype in rows.dtypes):
        raise ValueError("Expected integer outer_fold and inner0 through inner4 IDs")
    if set(rows.outer_fold) != set(FOLDS):
        raise ValueError("Expected outer fold IDs 0 through 4")
    for outer in FOLDS:
        held = rows.outer_fold.eq(outer)
        inner = rows[f"inner{outer}"]
        if not inner[held].eq(-1).all() or set(inner[~held]) != set(FOLDS):
            raise ValueError(f"Invalid question groups for outer fold {outer}")


class MathInputs:
    """One generator and one pre-answer prefix per question. No QA manifests."""

    def __init__(self, path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text(encoding="utf8"))
        self.model = self.meta["model"]
        if (self.model not in MODELS or self.meta["dataset"] != "math500"
                or self.meta["depths"] != [16, 64]):
            raise ValueError("Expected an Appendix J MATH-500 generator with depths [16, 64]")
        rows = pd.read_csv(self.path / "rows.csv", dtype={"question": str}, keep_default_na=False)
        if len(rows) != 500 or rows.question.nunique() != 500 or rows.question.eq("").any():
            raise ValueError("Expected one pre-answer prefix for each of 500 distinct questions")
        validate_math_folds(rows)
        self.rows = rows[["question", *FOLD_KEYS]]
        self._labels = rows[["failures", "count"]].apply(pd.to_numeric, errors="raise")
        self._fixed = {}

    def labels(self, ids):
        labels = self._labels.loc[ids]
        if (not np.isfinite(labels.to_numpy()).all() or (labels % 1 != 0).any().any()
                or (labels["count"] <= 0).any() or (labels.failures < 0).any()
                or (labels.failures > labels["count"]).any()):
            raise ValueError("Expected independent counts with 0 <= failures <= count and count > 0")
        return labels

    def raw_success(self, scorer, outer, excluded):
        """Keep adapted PRM exports separate for every permitted training set."""
        scope = self.meta.get(scorer + "_scope")
        if scope == "external":
            if scorer not in self._fixed:
                self._fixed[scorer] = read_success(self.path, scorer)
            return self._fixed[scorer]
        if scope == "split":
            name = "outer" if not excluded else "exclude_" + "_".join(map(str, excluded))
            return read_success(self.path / f"fold_{outer}" / name, scorer)
        raise ValueError(f"Set {scorer}_scope to external or split in meta.json")


def read_success(path, scorer):
    """Read native scalar probabilities or integrate conditional success quantiles."""
    if scorer == "scalar":
        scores = np.load(path / "scalar.npy", allow_pickle=False)
    elif scorer == "condot":
        with np.load(path / "condot.npz", allow_pickle=False) as archive:
            tau = np.asarray(archive["levels"], dtype=float)
            q = np.asarray(archive["quantiles"], dtype=float)
            if (tau.ndim != 1 or len(tau) < 2 or not np.isfinite(tau).all()
                    or tau[0] < 0 or tau[-1] > 1 or (np.diff(tau) <= 0).any()):
                raise ValueError("Quantile levels must strictly increase within [0, 1]")
            if (q.shape != (500, 10, 2, len(tau)) or not np.isfinite(q).all()
                    or (q < 0).any() or (q > 1).any() or (np.diff(q, axis=-1) < 0).any()):
                raise ValueError("Expected ordered conditional success quantiles per branch and depth")
            if "weights" in archive:
                weights = np.asarray(archive["weights"], dtype=float)
                if (weights.shape != tau.shape or not np.isfinite(weights).all()
                        or (weights < 0).any() or not np.isclose(weights.sum(), 1)):
                    raise ValueError("Supply nonnegative integration weights with unit sum")
                scores = np.average(q, axis=-1, weights=weights)
            else:
                if tau[0] != 0 or tau[-1] != 1:
                    raise ValueError("Provide quadrature weights for a grid missing either endpoint")
                scores = .5 * ((q[..., :-1] + q[..., 1:]) @ np.diff(tau))
    else:
        raise ValueError(f"Unknown PRM scorer {scorer}")
    if (scores.shape != (500, 10, 2) or not np.isfinite(scores).all()
            or (scores < -1e-12).any() or (scores > 1 + 1e-12).any()):
        raise ValueError("Expected native success scores with shape (500, 10, 2)")
    return np.clip(scores, 0, 1)


def _prm_scores(success, lab, train, query, calibration):
    """Fit one map per depth on allowed independent prefix outcomes."""
    trials = np.repeat(lab["count"].to_numpy(), 10)
    correct = trials - np.repeat(lab.failures.to_numpy(), 10)
    result = np.empty((len(query), 10, 2))
    for depth in range(2):
        logits = probability_to_score(success[train, :, depth].ravel())
        fit = fit_calibrator(CALIBRATORS[calibration], logits, correct, trials,
                             np.full(len(logits), 1 / 10))
        unseen = probability_to_score(success[query, :, depth].ravel())
        result[:, :, depth] = 1 - predict_probability(fit, unseen).reshape(-1, 10)
    return result


def _populate(fold, scorer, calibration):
    node = fold.node
    if scorer == "probe":
        states = np.load(node.path / "states.npy", mmap_mode="r", allow_pickle=False)
        failure = np.load(node.path / "branch_failure.npy", mmap_mode="r", allow_pickle=False)
        if states.ndim != 4 or states.shape[:3] != (500, 10, 2) or failure.shape != (500, 10):
            raise ValueError("Expected ten aligned branch outcomes and two states per branch")
    for excluded in SCOPES:
        train, query = fold.split(excluded)
        if scorer == "probe":
            targets = failure[train].ravel()
            if not np.isin(targets, [0, 1]).all():
                raise ValueError("Branch outcomes must be binary")
            width = states.shape[-1]
            probe = fit_probe(states[train, :, 1, :].reshape(-1, width), targets,
                              np.full(len(targets), 1 / 10), target_name="branch_failure")
            pair = probe.predict_probability(states[query].reshape(-1, width)).reshape(-1, 10, 2)
        else:
            success = node.raw_success(scorer, fold.outer, excluded)
            pair = _prm_scores(success, node.labels(train), train, query, calibration)
        # Fold.views reads only slots 1 and 3. No other depth enters this study.
        slots = np.zeros((len(query), 10, 4))
        slots[:, :, [1, 3]] = pair
        fold.set_scores(excluded, query, slots)


def _fit_fold(node, outer, scorer, protocol, calibration):
    fold = Fold(node, outer)
    fold.weights = np.ones(len(node.rows))  # one prefix per question and generator
    _populate(fold, scorer, calibration)
    grid = GRID if protocol == "nested" else GRID[:1]
    inner = inner_predictions(fold, ARMS, grid)
    choices = select_grid(inner, ARMS, grid)
    train, test, x, query = fold.views(None)
    lab = node.labels(train)
    n = lab["count"].to_numpy()
    y = lab.failures.to_numpy() / n
    rows = node.rows.loc[test, ["question", "outer_fold"]].assign(
        model=node.model, scorer=scorer, protocol=protocol, H=64)
    for arm in ARMS:
        selected = choices.loc[choices.arm.eq(arm) & choices.selected].iloc[0]
        reader = Readout(arm, (selected.beta, selected.lam)).fit(x, y, n)
        reader.alpha = selected.alpha
        rows[arm + "10"] = reader.predict(query)
        if arm == "T" and scorer == "probe":
            # Freeze the entire K=10 reader, including alpha, for the K=2 query.
            rows["T2"] = reader.predict(query[:, :2])
    return rows, choices.assign(model=node.model, outer_fold=outer, scorer=scorer, protocol=protocol)


def compare(node, scorers, protocol, calibration):
    """Run a generator independently. Join test counts after all predictions are fixed."""
    predictions, tuning = [], []
    for scorer in scorers:
        for outer in FOLDS:
            rows, choices = _fit_fold(node, outer, scorer, protocol, calibration)
            predictions.append(rows)
            tuning.append(choices)
    pred = pd.concat(predictions)
    draws = bootstrap(node.rows.assign(cluster_id=node.rows.question, dataset="math500"))
    labels = node.labels(node.rows.index)
    comparisons = []
    for scorer, rows in pred.groupby("scorer", sort=False):
        rows = rows.loc[node.rows.index]
        baseline = brier(rows.M10, labels.failures, labels["count"])
        for k in ((10, 2) if scorer == "probe" else (10,)):
            loss = brier(rows[f"T{k}"], labels.failures, labels["count"])
            paired = summarize(loss - baseline, np.ones(len(rows)), *draws)
            comparisons.append(dict(model=node.model, scorer=scorer, protocol=protocol,
                                    questions=len(rows), H=64, mean_K=10, trajuq_K=k,
                                    mean_brier=baseline.mean(), trajuq_brier=loss.mean(),
                                    difference=paired["value"], ci_low=paired["ci_low"],
                                    ci_high=paired["ci_high"]))
    return pred.reset_index(drop=True), pd.concat(tuning, ignore_index=True), pd.DataFrame(comparisons)

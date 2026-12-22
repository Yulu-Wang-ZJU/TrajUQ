"""Grouped reference baselines. Native scores and probability maps are separate."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..crossfit import FOLDS, SCOPES, Fold, masks
from ..scoring import question_weights
from ..probe import fit_probe, sep_weighted_two_class_sse_threshold
from .calibration_runtime import predict_probability, probability_to_score, select_and_refit_oof
from .features import NAMES
from .selection_runtime import QTN_LAMBDAS, select_qtn_lambda


def coordinate(method, scores):
    scores = np.asarray(scores, dtype=np.float64)
    if method == "ln_nll":
        return probability_to_score(-np.expm1(-np.maximum(scores, 0.)))
    if method in ("sample_consistency", "sep_probe", "semantic_density"):
        if not np.all((scores >= 0) & (scores <= 1)):
            raise ValueError("Expected native probabilities")
        return probability_to_score(scores)
    return scores


def current_probe(fold, labels, query_states=None):
    """Expand binomial counts after fitting the transform on prefix states."""
    node = fold.node
    x = node.array("current", (len(node.rows), None))
    keep = masks(node.model, x.shape[1])
    train = np.asarray(x[fold.train][:, keep], dtype=np.float32)
    query = x[fold.test] if query_states is None else query_states
    query = np.asarray(query[:, keep], dtype=np.float32)
    if len(train) <= 32 or train.shape[1] < 32:
        raise ValueError("Current-prefix Probe requires >32 training rows and >=32 dimensions")
    scaler = StandardScaler().fit(train)
    pca = PCA(n_components=32, whiten=True, svd_solver="randomized", random_state=0,
              n_oversamples=10, iterated_power=4, power_iteration_normalizer="QR")
    coords = pca.fit_transform(scaler.transform(train))
    c = labels.failures.to_numpy()
    k = labels["count"].to_numpy()
    w = fold.weights[fold.train]
    targets = np.r_[np.ones(len(c), dtype=int), np.zeros(len(c), dtype=int)]
    weights = np.r_[c * w, (k - c) * w]
    positive = weights > 0
    model = LogisticRegression(C=1., solver="lbfgs", max_iter=1000, tol=1e-4)
    model.fit(np.vstack([coords, coords])[positive], targets[positive], sample_weight=weights[positive])
    return model.predict_proba(pca.transform(scaler.transform(query)))[:, 1]


def sep_scores(fold, entropy):
    """Train H16 probes separately for inner OOF predictions and the outer test."""
    n = len(fold.node.rows)
    states = fold.node.array("states", (n, 10, 4, None))
    keep = masks(fold.node.model, states.shape[-1])
    pred = np.full(n, np.nan)
    # For each validation group h, score every other training group g using
    # a threshold and probe fitted without either g or h (Appendix B.6).
    by_fold = {h: np.full(n, np.nan) for h in FOLDS}
    for excluded in SCOPES:
        train, held = fold.split(excluded)
        weights = fold.weights[train]
        _, targets, _ = sep_weighted_two_class_sse_threshold(entropy[train], weights)
        def matrix(ids):
            return states[ids, :, 1, :].reshape(-1, states.shape[-1])[:, keep]
        model = fit_probe(matrix(train), np.repeat(targets, 10), np.repeat(weights / 10., 10),
                          target_name="sep_high_entropy")
        scores = model.predict_probability(matrix(held)).reshape(-1, 10).mean(1)
        if len(excluded) < 2:
            pred[held] = scores
            if excluded:
                by_fold[excluded[0]][held] = scores
        else:
            for h in excluded:
                other = fold.inner[held] != h
                by_fold[h][held[other]] = scores[other]
    if not np.isfinite(pred).all() or any(not np.isfinite(v[fold.train]).all()
                                          for v in by_fold.values()):
        raise ArithmeticError("Unfilled SEP scores")
    return {"sep_probe": pred, **{f"sep_exclude_{h}": v for h, v in by_fold.items()}}


def sre_scores(train, test, inner, c, k, w):
    """Use inner-training outcomes for each OOF choice and outer training for the final choice."""
    def choose(ids):
        candidates = {p: train[f"qtn_{p}"].to_numpy()[ids] for p in QTN_LAMBDAS}
        strata = train.loc[ids].groupby(["model", "dataset", "position"]).indices.values()
        return select_qtn_lambda(candidates, c[ids], k[ids], w[ids], strata=strata)[0]

    by_fold = {}
    choices = {}
    for group in sorted(set(inner)):
        held = inner == group
        value = choose(~held)
        choices[str(group)] = int(value)
        # Each penalty is a fixed, label-free candidate score. Use one
        # training-selected penalty on both sides of this calibration split.
        by_fold[group] = train[f"qtn_{value}"].to_numpy()
    value = choose(np.ones(len(train), dtype=bool))
    choices["outer"] = int(value)
    return train[f"qtn_{value}"].to_numpy(), test[f"qtn_{value}"].to_numpy(), by_fold, choices


def calibrated(method, train, test, inner):
    """One probability map per method and outer fold, pooled across the supplied nodes."""
    c, k = train.failures.to_numpy(), train["count"].to_numpy()
    weights = question_weights(train)
    record, by_fold = {}, None
    if method == "semantic_renyi_qtn":
        a, b, by_fold, record["penalty"] = sre_scores(train, test, inner, c, k, weights)
    else:
        a, b = train[method].to_numpy(), test[method].to_numpy()
        if method == "sep_probe":
            by_fold = {h: coordinate(method, train[f"sep_exclude_{h}"]) for h in FOLDS}
    selection = select_and_refit_oof(coordinate(method, a), c, k, weights, inner,
                                     scores_by_fold=by_fold)
    record.update({"calibrator": selection.selected_fit.to_dict(), "oof_nll": selection.oof_nll,
                   "oof_brier": selection.oof_brier})
    return predict_probability(selection.selected_fit, coordinate(method, b)), b, record


def run_fold(nodes, scores, methods, outer):
    fit_rows, test_rows = [], []
    for node, features in zip(nodes, scores, strict=True):
        fold = Fold(node, outer)
        frame = node.rows.assign(model=node.model, dataset=node.dataset, **features)
        labels = node.labels(fold.train)
        if "sep_probe" in methods:
            frame = frame.assign(**sep_scores(fold, features["sep_entropy"]))
        fit_rows.append(frame.loc[fold.train].assign(
            failures=labels.failures.to_numpy(), count=labels["count"].to_numpy()))
        test = frame.loc[fold.test].copy()
        if "current" in methods:
            test["current"] = current_probe(fold, labels)
        test_rows.append(test)
    train = pd.concat(fit_rows, ignore_index=True)
    test = pd.concat(test_rows, ignore_index=True)
    if set(train.question) & set(test.question):
        raise ValueError("Train and test questions overlap across nodes")
    inner = train[f"inner{outer}"].to_numpy()
    if train.assign(inner=inner).groupby("question").inner.nunique().max() != 1:
        raise ValueError("Inconsistent inner folds across nodes")
    rows, audit = [], {}
    for method in methods:
        if method == "current":
            pred = rank = test[method].to_numpy()
        else:
            pred, rank, audit[method] = calibrated(method, train, test, inner)
        keys = test[["model", "dataset", "question", "position", "outer_fold"]]
        # Table 2 comparison keys. Native observations differ across methods.
        rows.append(keys.assign(arm=NAMES[method], prediction=pred, ranking=rank,
                                protocol="fixed", K=10, H=64))
    return pd.concat(rows, ignore_index=True), audit

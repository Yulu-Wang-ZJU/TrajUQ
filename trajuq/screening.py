"""Equal-coverage risk screening from frozen out-of-fold predictions (Appendices G and H)."""

import numpy as np
import pandas as pd

from .scoring import bootstrap, question_weights, summarize


COVERAGE_PCT = np.arange(20, 101, 10)
# Each comparison uses the same questions, held-out folds and independent labels.
READERS = {
    "fixed": (("M", 10, 64), ("T", 2, 64)),
    "nested": (("M", 10, 64), ("M2", 10, 64), ("T", 10, 64)),
}
KEY = ["model", "dataset", "question", "position", "outer_fold"]
STRATA = ["model", "dataset", "position"]


def _align(table, protocols, *, include_unparsed=False):
    """Put every reader in the same record order before drawing questions."""
    base, scores = None, {}
    for protocol in protocols:
        for arm, k, h in READERS[protocol]:
            mask = (table["protocol"].eq(protocol) & table["arm"].eq(arm)
                    & table["K"].eq(k) & table["H"].eq(h))
            fields = KEY + ["C", "n_label", "is_smoke"]
            if include_unparsed:
                fields.append("unparsed_count")
            block = table.loc[mask, fields + ["prediction"]].sort_values(KEY).reset_index(drop=True)
            if block.empty:
                raise ValueError(f"Missing {protocol} {arm}({k},{h}). "
                                 "Use crossfit --protocol both --budget-grid for both analyses.")
            if block.duplicated(KEY).any():
                raise ValueError(f"Duplicate held-out records for {protocol} {arm}({k},{h})")
            scores[protocol, arm] = block.pop("prediction").to_numpy(dtype=float)
            if base is None:
                base = block
            elif not block.equals(base):
                raise ValueError("Screening requires identical held-out records and labels for all readers")
    if base["is_smoke"].nunique() != 1:
        raise ValueError("Cannot pool synthetic and model observations")
    return base, scores


def outcome_composition(table):
    """Appendices C.3 and G.1. Condition losses by class and decompose the pooled difference."""
    base, scores = _align(table, ("nested",), include_unparsed=True)
    index, draws = bootstrap(base.assign(cluster_id=base.question))
    w = question_weights(base)
    n = base.n_label.to_numpy()
    failed = base.C.to_numpy()
    unparsed = base.unparsed_count.to_numpy()
    m, t = scores["nested", "M"], scores["nested", "T"]
    rows = []
    for outcome, counts, target in (("unparsed", unparsed, 1),
                                    ("parsed_incorrect", failed - unparsed, 1),
                                    ("correct", n - failed, 0)):
        loss_m, loss_t = (m - target) ** 2, (t - target) ** 2
        mass = w * counts
        # Class shares and contributions use all trials in every question draw.
        share = summarize(100 * counts / n, w * n, index, draws)
        delta = summarize(1000 * (counts / n) * (loss_t - loss_m), w * n, index, draws)
        rows.append(dict(
            outcome=outcome, trials=int(counts.sum()), share_pct=share["value"],
            share_low_pct=share["ci_low"], share_high_pct=share["ci_high"],
            M_brier=np.average(loss_m, weights=mass) if mass.sum() else np.nan,
            T_brier=np.average(loss_t, weights=mass) if mass.sum() else np.nan,
            contribution_x1000=delta["value"], low_x1000=delta["ci_low"], high_x1000=delta["ci_high"],
            protocol="nested", K=10, H=64, questions=base.question.nunique(),
            nodes=base[["model", "dataset"]].drop_duplicates().shape[0],
            is_smoke=bool(base.is_smoke.iloc[0])))
    return pd.DataFrame(rows)


def _cumulative(weights, multiplicity, starts):
    """Aggregate tied scores, then prepend the empty selection to each draw."""
    groups = np.add.reduceat(multiplicity * weights, starts, axis=1)
    return np.column_stack((np.zeros(len(groups)), groups.cumsum(axis=1)))


def _selected_failures(risk, strata, question_index, draws, trials, failures):
    """Select within each stratum, rebuilding its weighted cutoff in every draw."""
    selected = np.zeros((len(draws), len(COVERAGE_PCT)))
    rows = np.arange(len(draws))
    for ids in strata:
        order = ids[np.argsort(risk[ids], kind="stable")]
        starts = np.r_[0, np.flatnonzero(np.diff(risk[order])) + 1]
        counts = draws[:, question_index[order]]
        mass = _cumulative(trials[order], counts, starts)
        loss = _cumulative(failures[order], counts, starts)

        # The score order stays fixed. The trial weight below a given score changes.
        # Interpolation across the whole tied block gives every member the same
        # inclusion fraction. Only trial masses determine the fraction.
        for j, pct in enumerate(COVERAGE_PCT[:-1]):
            target = mass[:, -1] * (pct / 100.0)
            left = np.count_nonzero(mass[:, 1:] < target[:, None], axis=1)
            lower = mass[rows, left]
            width = mass[rows, left + 1] - lower
            fraction = np.divide(target - lower, width, out=np.zeros_like(width), where=width > 0)
            below = loss[rows, left]
            selected[:, j] += below + fraction * (loss[rows, left + 1] - below)
    # At full coverage every reader retains precisely the same outcomes.
    selected[:, -1] = draws @ np.bincount(question_index, weights=failures, minlength=draws.shape[1])
    return selected


def _summary(values, metric, unit, **metadata):
    """First row is the original sample. The remaining rows are paired draws."""
    lower, upper = np.quantile(values[1:], [0.025, 0.975], axis=0)
    return pd.DataFrame({
        **metadata, "coverage_pct": COVERAGE_PCT, "focus_50": COVERAGE_PCT == 50,
        metric: values[0], f"ci_low_{unit}": lower, f"ci_high_{unit}": upper,
    })


def screen(table, protocol="both"):
    """Return pooled percentage rates and paired percentage-point contrasts."""
    protocols = tuple(READERS) if protocol == "both" else (protocol,)
    base, scores = _align(table, protocols)
    question_index, multiplicity = bootstrap(base.assign(cluster_id=base.question))
    draws = np.vstack((np.ones(multiplicity.shape[1], dtype=multiplicity.dtype), multiplicity))
    strata = list(base.groupby(STRATA, sort=True).indices.values())

    # Every question contributes unit record weight across its models and prefixes.
    w = question_weights(base)
    trials = w * base.n_label.to_numpy()
    failures = w * base.C.to_numpy()
    totals = draws @ np.bincount(question_index, weights=trials, minlength=draws.shape[1])
    retained = totals[:, None] * (COVERAGE_PCT / 100.0)
    scope = dict(questions=base.question.nunique(), prefixes=len(base), strata=len(strata),
                 nodes=base[["model", "dataset"]].drop_duplicates().shape[0],
                 is_smoke=bool(base.is_smoke.iloc[0]))
    rates, contrasts = [], []
    for name in protocols:
        estimates = {}
        for arm, k, h in READERS[name]:
            selected = _selected_failures(scores[name, arm], strata, question_index, draws,
                                          trials, failures)
            estimates[arm] = 100.0 * selected / retained
            rates.append(_summary(estimates[arm], "failure_pct", "pct",
                                  protocol=name, arm=arm, K=k, H=h, **scope))
        for arm in estimates:
            if arm != "T":
                contrasts.append(_summary(estimates["T"] - estimates[arm], "difference_pp", "pp",
                                          protocol=name, contrast=f"T-{arm}", **scope))
    return pd.concat(rates, ignore_index=True), pd.concat(contrasts, ignore_index=True)

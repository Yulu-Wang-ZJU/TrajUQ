"""Frozen observation budgets (paper Sections 5.2–5.3 and Appendices E, F, H)."""
import numpy as np
import pandas as pd

from .experiment import BUDGETS
from .metrics import brier
from .scoring import bootstrap, question_weights

KEY = ["model", "dataset", "question", "position", "outer_fold"]
REFERENCE = BUDGETS.index((10, 64))
TWO_BRANCH = BUDGETS.index((2, 64))


def _aligned_grid(readouts):
    """Align both arms and all 24 allocations by original prefix identity."""
    if "tokens" not in readouts:
        raise ValueError("Budget analysis needs token costs from nodes with raw_lengths.npy")
    frame = readouts.loc[readouts.protocol.eq("fixed") & readouts.arm.isin(["M", "T"])]
    groups = frame.groupby(["arm", "K", "H"], sort=False).indices
    expected = {(arm, k, h) for arm in ("M", "T") for k, h in BUDGETS}
    if set(groups) != expected:
        raise ValueError("Supply fixed M and T for all 24 settings from crossfit --budget-grid")

    def part(arm, k, h):
        return frame.iloc[groups[arm, k, h]].set_index(KEY, verify_integrity=True).sort_index()

    base = part("M", 10, 64)
    failures, n = base.C.to_numpy(), base.n_label.to_numpy()
    values = {name: np.empty((len(base), len(BUDGETS))) for name in ("M", "T", "tokens")}
    for i, (k, h) in enumerate(BUDGETS):
        for arm in ("M", "T"):
            block = part(arm, k, h)
            if not block.index.equals(base.index):
                raise ValueError(f"Unpaired support for {arm} at K={k}, H={h}")
            cost = block.tokens.to_numpy(dtype=float)
            if not np.isfinite(cost).all() or (cost < 0).any() or (cost > k * h).any():
                raise ValueError("Expected observed tokens within the K × H ceiling")
            if arm == "M":
                values["tokens"][:, i] = cost
            elif not np.array_equal(values["tokens"][:, i], cost):
                raise ValueError("Matched M and T must use identical observation budgets")
            values[arm][:, i] = brier(block.prediction.to_numpy(), failures, n)
    return base.reset_index(), values


def _estimates(values, weight, ix, mult):
    """First row is the point estimate. Later rows reuse the same question draws."""
    numer = np.zeros((mult.shape[1], values.shape[1]))
    np.add.at(numer, ix, values * weight[:, None])
    denom = np.bincount(ix, weights=weight, minlength=mult.shape[1])
    totals = mult @ denom
    if np.any(totals <= 0):
        raise ValueError("A bootstrap draw has no observations for this subgroup")
    return np.vstack([numer.sum(axis=0) / denom.sum(), (mult @ numer) / totals[:, None]])


def _interval(name, series):
    lo, hi = np.quantile(series[1:], [.025, .975])
    return {name: series[0], f"{name}_se": series[1:].std(ddof=1),
            f"{name}_ci_low": lo, f"{name}_ci_high": hi}


def _simultaneous(delta):
    """Appendix H.1 uses the maximum over all allocations, including K=1."""
    observed, draws = delta[0], delta[1:]
    se = draws.std(axis=0, ddof=1)
    # A constant contrast has zero width and contributes zero to the maximum.
    se[np.ptp(draws, axis=0) <= 32 * np.finfo(float).eps] = 0
    centered = np.abs(draws - observed)
    scaled = np.divide(centered, se, out=np.zeros_like(centered), where=se > 0)
    critical = np.quantile(scaled.max(axis=1), .95)
    return critical, se


def _reductions(baseline, alternative):
    return np.divide(baseline - alternative, baseline,
                     out=np.full_like(baseline, np.nan), where=baseline > 0)


def summarize_budgets(readouts):
    """Compute matched and cross-budget contrasts without changing the fitted readers."""
    rows, values = _aligned_grid(readouts)
    ix, mult = bootstrap(rows.assign(cluster_id=rows.question))
    w = question_weights(rows)
    trial_weight = w * rows.n_label.to_numpy()
    m, t = (_estimates(values[arm], trial_weight, ix, mult) for arm in ("M", "T"))
    tokens = _estimates(values["tokens"], w, ix, mult)
    if np.any(tokens[:, REFERENCE] <= 0):
        raise ValueError("Reference token count must be positive to measure savings")
    ratio = tokens / tokens[:, [REFERENCE]]
    matched_delta = t - m
    cross_delta = t - m[:, [REFERENCE]]
    critical, se = _simultaneous(cross_delta)

    matched, cross = [], []
    for i, (k, h) in enumerate(BUDGETS):
        row = dict(K=k, H=h, ceiling=k*h)
        for name, x in [("tokens", tokens), ("brier_M", m), ("brier_T", t),
                        ("T_minus_M", matched_delta)]:
            row.update(_interval(name, x[:, i]))
        matched.append(row)
        if k >= 2:
            d = cross_delta[0, i]
            cross.append(dict(K=k, H=h, tokens=tokens[0, i], brier_T=t[0, i],
                              brier_M_reference=m[0, REFERENCE], T_minus_reference=d,
                              delta_se=se[i], simultaneous_low=d-critical*se[i],
                              simultaneous_high=d+critical*se[i],
                              token_savings=1-ratio[0, i],
                              relative_brier_reduction=_reductions(m[0, [REFERENCE]], t[0, [i]])[0],
                              **_interval("token_ratio", ratio[:, i])))

    grid = pd.DataFrame(matched)
    multi = grid.K.to_numpy() >= 2
    summary = dict(allocations=len(grid), matched_T_lower=int((matched_delta[0] < 0).sum()),
                   multibranch_allocations=int(multi.sum()),
                   mean_M=m[0, multi].mean(), mean_T=t[0, multi].mean(),
                   mean_absolute_reduction=(m[0, multi] - t[0, multi]).mean(),
                   mean_relative_reduction=_reductions(m[0, multi], t[0, multi]).mean(),
                   simultaneous_critical=critical, bootstrap_draws=len(mult),
                   lower_cost_multibranch_below_reference=sum(
                       r["simultaneous_high"] < 0 and r["token_savings"] > 0 for r in cross))

    ceiling = pd.cut(grid.ceiling, bins=[0, 32, 64, 128, 256, 512, 640])
    ranges = grid.groupby(ceiling.rename("ceiling_range"), observed=True)[
        ["tokens", "brier_M", "brier_T"]].mean().reset_index()

    pairs = []
    for first, second in [((5, 64), (10, 32)), ((8, 64), (10, 64))]:
        a, b = BUDGETS.index(first), BUDGETS.index(second)
        row = dict(K_first=first[0], H_first=first[1], K_second=second[0], H_second=second[1])
        for name, x in [("tokens", tokens), ("brier_M", m), ("brier_T", t)]:
            row.update(_interval(name + "_delta", x[:, a] - x[:, b]))
        pairs.append(row)

    # Restrict the original weights and bootstrap draws, retaining the same pairing.
    groups = []
    diff = values["T"][:, [TWO_BRANCH]] - values["M"][:, [REFERENCE]]
    for field in ("dataset", "model"):
        for name, ids in rows.groupby(field, sort=True).indices.items():
            series = _estimates(diff[ids], trial_weight[ids], ix[ids], mult)[:, 0]
            groups.append(dict(group_by=field, group=name, questions=len(np.unique(ix[ids])),
                               **_interval("T2_minus_M10", series)))

    reports = {"matched": grid, "cross_budget": pd.DataFrame(cross), "summary": pd.DataFrame([summary]),
               "groups": pd.DataFrame(groups), "ceiling_ranges": ranges,
               "allocation_pairs": pd.DataFrame(pairs)}
    scope = dict(is_smoke=bool(rows.is_smoke.iloc[0]), nodes=rows[["model", "dataset"]].drop_duplicates().shape[0],
                 pooled_questions=rows.question.nunique(), pooled_prefixes=len(rows),
                 outer_folds=rows.outer_fold.nunique())
    return {key: table.assign(**scope) for key, table in reports.items()}

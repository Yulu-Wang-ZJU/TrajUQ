"""Appendix I. Select from fixed TriviaQA pools and compare paired failures."""
import numpy as np
import pandas as pd

from .crossfit import DEPTHS
from .scoring import bootstrap


POOL = ["model", "question"]
SINGLE = "Single answer"
METHODS = {
    "current": "Current-prefix Probe",
    "entropy": "GUARD-style selection",
    "probe": "Branch probe",
    "trajuq": "TrajUQ",
}


def read_candidates(path):
    # Preserve literal answer strings such as "NA", including empty answers.
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {*POOL, "dataset", "position", "outer_fold", "branch_id", "H",
                "failure", "probe", "trajuq"}
    if frame.empty or not required.issubset(frame.columns):
        raise ValueError(f"Expected candidate rows with columns {sorted(required)}")
    if not (frame.dataset.eq("triviaqa") & frame.position.eq("P025")).all():
        raise ValueError("Use only TriviaQA candidates at P025")
    if frame[POOL].eq("").any().any():
        raise ValueError("Missing model or question ID")
    for field, valid in (("outer_fold", range(5)), ("H", DEPTHS),
                         ("branch_id", range(20)), ("failure", [0, 1])):
        values = pd.to_numeric(frame[field], errors="raise")
        if not values.isin(valid).all():
            raise ValueError(f"Invalid {field}")
        frame[field] = values.astype(int)
    for name in METHODS:
        if name not in frame:
            continue
        score = pd.to_numeric(frame[name], errors="raise")
        if not np.isfinite(score).all() or (score < 0).any() or (name != "entropy" and (score > 1).any()):
            raise ValueError(f"Invalid or incomplete {name} scores")
        frame[name] = score
    if not frame.groupby("question").outer_fold.nunique().eq(1).all():
        raise ValueError("Every question must use a single outer fold across all models")
    if frame.groupby(POOL).ngroups != frame.model.nunique() * frame.question.nunique():
        raise ValueError("All models must cover the same questions")
    branch = [*POOL, "branch_id"]
    if (frame.duplicated([*branch, "H"]).any()
            or not frame.groupby(branch).size().eq(len(DEPTHS)).all()
            or not frame.groupby(POOL).branch_id.nunique().eq(10).all()):
        raise ValueError("Each pool needs the same ten candidates at all four checkpoints")
    immutable = [c for c in ("failure", "answer", "entropy") if c in frame]
    if frame.groupby(branch)[immutable].nunique().gt(1).any().any():
        raise ValueError("Answer, outcome and full-continuation entropy must be fixed per branch")
    return frame


def choose(frame):
    """Rank independently at each checkpoint and retain the final failure per pool."""
    end = frame[frame.H == DEPTHS[-1]]
    risk = end.groupby(POOL).failure.mean().to_frame(SINGLE)
    selections = []
    for name, method in METHODS.items():
        if name not in frame:
            continue
        # GUARD uses one score over the entire continuation. Read its single
        # copy on the last row without attributing a short observation budget.
        source = end if name == "entropy" else frame
        ordered = source.sort_values([name, "branch_id"])
        best = ordered.drop_duplicates([*POOL, "H"])
        final = best[best.H == DEPTHS[-1]]
        risk[method] = final.set_index(POOL).failure
        columns = [*POOL, "outer_fold", "branch_id", "failure"]
        if "answer" in best:
            columns.append("answer")
        chosen = best[columns].assign(method=method, score=best[name],
                                      checkpoint=best.H.astype(str), final=best.H.eq(DEPTHS[-1]))
        if name == "entropy":
            chosen["checkpoint"] = "full"
        selections.append(chosen)
    choices = pd.concat(selections, ignore_index=True)
    # Numeric ordering for display only. Each candidate remains available at every depth.
    order = {str(h): h for h in DEPTHS} | {"full": np.inf}
    choices = choices.assign(depth=choices.checkpoint.map(order))
    return choices.sort_values([*POOL, "method", "depth"]).drop(columns="depth"), risk


def summarize(risk):
    """Average models inside each question before drawing paired question samples."""
    per_question = risk.groupby(level="question").mean() * 100
    per_model = risk.groupby(level="model").mean() * 100
    rates = per_question.mean()
    keys = pd.DataFrame({"cluster_id": per_question.index, "dataset": "triviaqa"})
    index, mult = bootstrap(keys)
    draws = mult[:, index] @ per_question.to_numpy() / len(keys)
    draws = pd.DataFrame(draws, columns=risk.columns)
    pairs = [(name, SINGLE) for name in risk.columns if name != SINGLE]
    pairs += [(METHODS["trajuq"], METHODS[c]) for c in ("entropy", "probe")
              if METHODS[c] in risk.columns]
    contrasts = []
    for left, right in pairs:
        difference = per_model[left] - per_model[right]
        low, high = np.quantile(draws[left] - draws[right], [.025, .975])
        contrasts.append(dict(method=left, reference=right, difference_pp=rates[left] - rates[right],
                              ci_low_pp=low, ci_high_pp=high, models_lower=int((difference < 0).sum())))
    contrasts = pd.DataFrame(contrasts)
    pooled = rates.rename_axis("method").reset_index(name="failure_pct")
    versus_single = contrasts[contrasts.reference == SINGLE].drop(columns=["reference", "models_lower"])
    pooled = pooled.merge(versus_single, on="method", how="left", validate="one_to_one")
    models = per_model.reset_index().melt(id_vars="model", var_name="method", value_name="failure_pct")
    models["difference_pp"] = models.failure_pct - models.model.map(per_model[SINGLE])
    return pooled, models, contrasts

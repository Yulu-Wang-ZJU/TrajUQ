"""Build the Brier panels and paired comparisons in Tables 1 and 2."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from trajuq.reporting import load_readouts
from trajuq.scoring import bootstrap, stat

NESTED = ("M", "U", "M2", "L", "T")
BASELINES = ("LN-NLL", "EigenScore", "SEP-style Probe", "Effective Rank",
             "Sample Consistency", "Semantic Entropy", "KLE", "Semantic Density",
             "SRE-UQ", "Current-prefix Probe")
TASKS = ("mmlu_pro", "strategyqa", "triviaqa")


def question_losses(frame):
    # Equal trial counts and equal prefix/model weights within each question.
    p = frame.prediction
    r = frame.C / frame.n_label
    loss = (p - r) ** 2 + r * (1 - r)
    keys = ["dataset", "question", "protocol", "arm"]
    wide = frame.assign(loss=loss).groupby(keys)["loss"].mean().unstack(["protocol", "arm"])
    if wide.isna().any().any():
        raise ValueError("Incomplete method coverage")
    return wide


def panels(frame):
    wide = question_losses(frame)
    questions = wide.index.to_frame(index=False).rename(columns={"question": "cluster_id"})
    ix, mult = bootstrap(questions)
    smoke = bool(frame.is_smoke.iloc[0])
    meta = dict(is_smoke=smoke, nodes=len(frame[["model", "dataset"]].drop_duplicates()),
                outer_folds=frame.outer_fold.nunique())
    available = set(wide.columns)
    if not {("nested", a) for a in NESTED} <= available or not {("fixed", "M"), ("fixed", "T")} <= available:
        raise ValueError("Run crossfit with --protocol both")
    missing = [a for a in BASELINES if ("fixed", a) not in available]
    fixed = [a for a in BASELINES if a not in missing] + ["M", "T"]
    if len(available) != len(NESTED) + len(fixed):
        raise ValueError("Unexpected methods or protocols at the reference budget")

    nested_rows, fixed_rows, pairs = [], [], []
    scopes = [t for t in TASKS if questions.dataset.eq(t).any()]
    for scope in [*scopes, "Pooled"]:
        use = np.ones(len(ix), bool) if scope == "Pooled" else questions.dataset.eq(scope).to_numpy()
        weights = mult[:, ix[use]].astype(float)
        weights /= weights.sum(axis=1, keepdims=True)
        details = dict(scope=scope, questions=int(use.sum()), **meta)
        for protocol, arms, output in (("nested", NESTED, nested_rows), ("fixed", fixed, fixed_rows)):
            if protocol == "nested" and scope != "Pooled":
                continue
            values = np.column_stack([wide[protocol, arm].to_numpy()[use] for arm in arms])
            estimates = values.mean(axis=0)
            draws = weights @ values
            controls = ["M", "M2", "L", "U"] if protocol == "nested" else arms[:-1]
            for i, arm in enumerate(arms):
                stats = stat(estimates[i], draws[:, i])
                output.append(dict(**details, arm=arm, brier=stats["value"], se=stats["se"],
                                   ci_low=stats["ci_low"], ci_high=stats["ci_high"]))
            for arm in controls:
                i = arms.index(arm)
                level = .975 if (protocol, arm) == ("nested", "L") else .95
                delta = stat(estimates[-1] - estimates[i], draws[:, -1] - draws[:, i], level)
                pairs.append(dict(**details, protocol=protocol, contrast="T-" + arm,
                                  delta_x1000=1000 * delta["value"], level=level,
                                  ci_low_x1000=1000 * delta["ci_low"], ci_high_x1000=1000 * delta["ci_high"]))
    return nested_rows, fixed_rows, pairs, missing


def markdown(nested, fixed, pairs, missing):
    info = nested[0]
    lines = ["# QA results at K=10, H=64", "",
             f"{info['questions']} questions across {info['nodes']} model–task pairs and "
             f"{info['outer_folds']} outer folds.", ""]
    if info["is_smoke"]:
        lines += ["**Synthetic observations. For software checks only.**", ""]
    if missing:
        lines += ["Omitted baselines — " + ", ".join(missing) + ".", ""]
    if info["nodes"] != 39 or info["questions"] != 540 or info["outer_folds"] != 5:
        lines += ["This report covers a subset of the study.", ""]

    def cell(row):
        return f"{row['brier']:.4f} ± {row['se']:.6f}"
    lines += ["## Table 1 · Nested readouts", "", "| Readout | Pooled Brier ± SE |", "|---|---:|"]
    lines += [f"| {row['arm']} | {cell(row)} |" for row in nested]
    lines += ["", "| Contrast | 1,000 × ΔBrier | Level | Paired interval (× 1,000) |", "|---|---:|---:|---:|"]
    for row in pairs:
        if row["protocol"] == "nested":
            lines.append(f"| {row['contrast']} | {row['delta_x1000']:.3f} | {100*row['level']:g}% "
                         f"| [{row['ci_low_x1000']:.3f}, {row['ci_high_x1000']:.3f}] |")
    columns = list(dict.fromkeys(row["scope"] for row in fixed))
    names = {"mmlu_pro": "MMLU-Pro", "strategyqa": "StrategyQA", "triviaqa": "TriviaQA"}
    cells = {(r["arm"], r["scope"]): cell(r) for r in fixed}
    lines += ["", "## Table 2 · Fixed reference", "", "Brier ± question-bootstrap SE.", "",
              "| Method | " + " | ".join(names.get(c, c) for c in columns) + " |",
              "|---|" + "---:|" * len(columns)]
    for arm in dict.fromkeys(r["arm"] for r in fixed):
        lines.append("| " + arm + " | " + " | ".join(cells[arm, col] for col in columns) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=Path, nargs="+", required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, nargs="+", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = load_readouts(args.nodes, args.predictions, baselines=args.baselines, reference_only=True)
    rows1, rows2, pairs, missing = panels(data)
    report = markdown(rows1, rows2, pairs, missing)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("table1", rows1), ("table2", rows2), ("paired", pairs)):
        pd.DataFrame(rows).to_csv(args.out / f"{name}.csv", index=False)
    (args.out / "tables.md").write_text(report, encoding="utf8")


if __name__ == "__main__":
    main()

"""Join completed predictions to independent outcomes. Never used by fitting."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from trajuq.crossfit import Node, DEFAULT_QUESTIONS, check_collection_scope
from trajuq.scoring import bootstrap, question_weights, summarize, losses, auc

from trajuq.reporting import ID, METHOD, attach_outcomes, check_manifests, load_predictions


def evaluate(pred, nodes, with_bootstrap=False, by_task=False):
    if "ranking" not in pred:
        pred = pred.assign(ranking=pred.prediction)
    if pred.duplicated(ID + METHOD).any():
        raise ValueError("Predictions must be unique per method, budget, and prefix")
    table = attach_outcomes(pred, nodes)
    if not table.n_label.eq(10).all():
        raise ValueError("The QA reports require ten independent label trials per prefix")
    groups = table.groupby(METHOD, sort=True)
    records = []
    if with_bootstrap:
        # Use a single stratified question draw matrix for all scopes and methods.
        questions = table[["question", "dataset"]].drop_duplicates().reset_index(drop=True)
        ix, mult = bootstrap(questions.assign(cluster_id=questions.question))
        lookup = dict(zip(questions.question, ix))
    for keys, group in groups:
        scopes = [("Pooled", group)]
        if by_task:
            scopes.extend(group.groupby("dataset"))
        for name, data in scopes:
            data = data.sort_values(ID).reset_index(drop=True)
            frame = data.assign(cluster_id=data.question, family=data.model, scale="",
                                prefix_name=data.position, K=data.n_label,
                                question_weight=question_weights(data))
            w = frame.question_weight.to_numpy()
            row = dict(zip(METHOD, keys), scope=name, questions=frame.question.nunique(), prefixes=len(frame))
            values = losses(frame, frame.prediction.to_numpy())
            if "tokens" in frame and frame.tokens.notna().all():
                values["tokens"] = frame.tokens.to_numpy()
            if with_bootstrap:
                ix = frame.question.map(lookup).to_numpy(int)
            for metric, vector in values.items():
                row[metric] = float(np.average(vector, weights=w))
                if with_bootstrap:
                    stats = summarize(vector, w, ix, mult)
                    for k in ("se", "ci_low", "ci_high"):
                        row[metric + "_" + k] = stats[k]
            (row["stratified_auroc"], row["eligible_strata"], row["total_strata"],
             row["eligible_trial_fraction"]) = auc(frame, frame.ranking.to_numpy(), coverage=True)
            records.append(row)
    return pd.DataFrame(records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nodes", type=Path, nargs="+", required=True)
    p.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    p.add_argument("--predictions", type=Path, nargs="+", required=True)
    p.add_argument("--by-task", action="store_true")
    p.add_argument("--bootstrap", action="store_true", help="2,000 stratified question draws for losses")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    nodes = [Node(path, a.questions) for path in a.nodes]
    check_collection_scope(nodes)
    folds = check_manifests(a.predictions, nodes)
    pred = load_predictions(a.predictions)
    if set(pred.outer_fold.unique()) != folds:
        p.error("Prediction rows do not cover the declared outer folds")
    report = evaluate(pred, nodes, a.bootstrap, a.by_task)
    report["collection_protocol"] = nodes[0].meta.get("collection_protocol") or "unversioned"
    report["is_smoke"] = bool(nodes[0].meta.get("is_smoke"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(a.out, index=False, mode="x")
    print("Wrote", len(report), "rows to", a.out)


if __name__ == "__main__":
    main()

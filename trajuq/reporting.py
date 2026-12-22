"""Shared, keyed input for offline QA reports. No estimator is fitted here."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .crossfit import KEY, Node, check_collection_scope

ID = ["model", "dataset", *KEY, "outer_fold"]
METHOD = ["protocol", "arm", "K", "H"]


def load_predictions(paths):
    pieces = []
    for path in paths:
        path = Path(path)
        if path.is_dir():
            path = path / "predictions.csv"
        if (path.parent / "run.json").exists() and (path.parent / "tuning.csv").exists():
            if not (path.parent / "COMPLETE").is_file():
                raise ValueError(f"Unfinished readout output at {path.parent}")
        frame = pd.read_csv(path, dtype={k: str for k in ID[:-1]})
        if "experiment" in frame or not set(ID + ["arm", "prediction"]) <= set(frame):
            raise ValueError(f"Use main QA predictions only, not Appendix J exports: {path}")
        # An old Table 2 baseline export has native ranks but no comparison keys.
        # Never infer a frozen fit from a missing readout protocol.
        is_baseline = (path.parent / "selection.json").is_file()
        if is_baseline:
            from .baselines.features import NAMES
            if "ranking" not in frame or not frame.arm.isin(NAMES.values()).all():
                raise ValueError(f"Expected named Table 2 baselines with native ranks: {path}")
            for field, value in (("protocol", "fixed"), ("K", 10), ("H", 64)):
                if field in frame and not frame[field].eq(value).all():
                    raise ValueError(f"Wrong Table 2 comparison key {field} in {path}")
                frame[field] = value
        else:
            from .experiment import ARMS, BUDGETS
            if not set(METHOD) <= set(frame):
                raise ValueError(f"Readouts must declare protocol, arm, K and H: {path}")
            for protocol, arm, k, h in frame[METHOD].drop_duplicates().itertuples(index=False, name=None):
                nested = protocol == "nested" and arm in ARMS and (k, h) == (10, 64)
                fixed = protocol == "fixed" and arm in ("M", "T") and (k, h) in BUDGETS
                if not (nested or fixed):
                    raise ValueError(f"Unsupported main QA readout or budget in {path}")
            frame["ranking"] = frame.prediction
        pieces.append(frame)
    pred = pd.concat(pieces, ignore_index=True)
    if (pred.empty or pred.duplicated(ID + METHOD).any()
            or pred[ID + METHOD].isna().any().any()
            or not pred.prediction.between(0, 1).all() or not np.isfinite(pred.ranking).all()):
        raise ValueError("Invalid predictions or duplicate keys")
    return pred


def attach_outcomes(pred, nodes, *, include_unparsed=False):
    """Join only the requested outer folds and enforce identical method support."""
    targets = []
    requested_folds = pred.outer_fold.unique()
    for node in nodes:
        rows = node.rows
        selected = rows.loc[rows.outer_fold.isin(requested_folds)]
        outcomes = node.labels(selected.index, include_unparsed=include_unparsed)
        target = selected[KEY + ["outer_fold"]].assign(
            model=node.model, dataset=node.dataset,
            C=outcomes.failures, n_label=outcomes["count"])
        if include_unparsed:
            target["unparsed_count"] = outcomes.unparsed_count
        targets.append(target)
    truth = pd.concat(targets, ignore_index=True)
    if truth.empty or truth.duplicated(ID).any():
        raise ValueError("Empty or duplicate node data")
    table = pred.merge(truth, on=ID, how="left", validate="many_to_one", indicator=True)
    if not table._merge.eq("both").all():
        raise ValueError("Prediction keys or outer-fold membership do not match outcomes")
    groups = table.groupby(METHOD, sort=True)
    if not groups.size().eq(len(truth)).all():
        raise ValueError("All methods must cover the same requested nodes and folds")
    return table.drop(columns="_merge")


def check_manifests(paths, sources):
    """Match every completed main QA run to the same input collections."""
    expected = {(n.model, n.dataset): n for n in sources}
    if len(expected) != len(sources):
        raise ValueError("Duplicate model/task directory")
    folds = None
    for path in paths:
        path = Path(path)
        if not path.is_dir():
            path = path.parent
        is_baseline = (path / "selection.json").is_file()
        if not is_baseline and not (path / "COMPLETE").is_file():
            raise ValueError(f"Expected completed crossfit directory: {path}")
        meta = json.loads((path / ("selection.json" if is_baseline else "run.json")).read_text(encoding="utf8"))
        if not is_baseline:
            if "experiment" in meta or "protocols" not in meta:
                raise ValueError("Use the main QA crossfit run, not an appendix comparison")
        if meta.get("collection_protocol") != sources[0].meta.get("collection_protocol"):
            raise ValueError("Predictions and nodes use different collection protocols")
        if folds is None:
            folds = set(meta["folds"])
        elif set(meta["folds"]) != folds:
            raise ValueError(f"Different outer-fold coverage in {path}")
        entries = meta["nodes"]
        if len(entries) != len(expected) or {(row["model"], row["dataset"]) for row in entries} != set(expected):
            raise ValueError(f"Different pooling scope in {path}")
        for row in entries:
            node = expected[row["model"], row["dataset"]]
            if bool(row.get("is_smoke", meta.get("is_smoke"))) != bool(node.meta.get("is_smoke")):
                raise ValueError(f"Inconsistent smoke flag in {path}")
            if row.get("run_id") != node.meta.get("run_id"):
                raise ValueError(f"Collection settings changed for {node.path}")
            if row.get("collection_id") != node.meta.get("collection_id"):
                raise ValueError(f"Different collection_id for {node.model}/{node.dataset} in {path}. "
                                 "Supply the original node used to generate these predictions.")
    return folds


def load_readouts(nodes, predictions, *, baselines=(), reference_only=False, include_unparsed=False):
    """Read scripts.crossfit outputs with their matching collection directories."""
    sources = [Node(path) for path in nodes]
    smoke = {bool(n.meta.get("is_smoke")) for n in sources}
    check_collection_scope(sources)
    paths = [Path(predictions), *map(Path, baselines)]
    folds = check_manifests(paths, sources)
    pred = load_predictions(paths)
    if set(pred.outer_fold.unique()) != folds:
        raise ValueError("Prediction rows do not cover the declared outer folds")
    if reference_only:
        pred = pred.loc[pred.K.eq(10) & pred.H.eq(64)].copy()
    if pred.empty:
        raise ValueError("No predictions for this report")
    joined = attach_outcomes(pred, sources, include_unparsed=include_unparsed)
    if not joined.n_label.eq(10).all():
        raise ValueError("The QA protocol uses ten independent label trials per prefix")
    joined["is_smoke"] = smoke.pop()
    return joined

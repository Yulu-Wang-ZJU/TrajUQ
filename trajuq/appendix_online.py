"""Online, single-restart decisions from Appendix J.7, isolated by task and question."""
from dataclasses import dataclass
from random import Random

import numpy as np
import pandas as pd

from .collection.broad_config import deterministic_branch_seed
from .readout import Geometry, Readout, select


@dataclass(frozen=True)
class Design:
    model: str
    questions: int
    prefix: int
    depths: tuple[int, int]
    cap: int


DESIGNS = {
    "strategyqa": Design("Qwen/Qwen2.5-72B-Instruct", 180, 16, (8, 16), 192),
    "math500": Design("Qwen/Qwen3.8-27B", 500, 512, (16, 64), 65536),
}
POLICIES = {"single": "Single generation", "random": "Random restart",
            "M": "Mean-guided restart", "T": "TrajUQ-guided restart"}


def partitions(questions, splits):
    """Yield explicitly assigned, disjoint roles for each test fold."""
    if (not questions or any(not isinstance(q["question"], str) or not q["question"].strip()
                             for q in questions)
            or len({q["question"] for q in questions}) != len(questions)):
        raise ValueError("Supply one prompt per unique question")
    folds = {q["outer_fold"] for q in questions}
    if not all(type(f) is int for f in folds) or set(splits) != {str(f) for f in folds}:
        raise ValueError("Specify a training partition for every integer outer fold")
    for fold in sorted(folds):
        role = splits[str(fold)]
        blocks = [list(role[k]) for k in ("scorer", "fit", "tune")] + [[fold]]
        flat = [f for group in blocks for f in group]
        if (not all(blocks) or len(blocks[1]) < 2 or any(type(f) is not int for f in flat)
                or set(flat) != folds or len(set(flat)) != len(flat)):
            raise ValueError("Partition folds into scorer, fit (at least two), tune and test")
        yield fold, *([q for q in questions if q["outer_fold"] in block] for block in blocks)


class Attempt:
    """One seed and question. Generate a suffix only after a policy chooses it."""

    def __init__(self, backend, task, question, seed):
        self.backend, self.task = backend, task
        self.q, self.seed, self.spec = question, seed, DESIGNS[task]
        self.prompt = list(backend.encode(question["prompt"]))
        self.prefix, self.finished = self.draw(self.prompt, self.spec.prefix, "prefix")
        self.current, self.auxiliary = [], []
        self.current_done = self.finished
        self.observations = {}

    def key(self, stream, i=0):
        return deterministic_branch_seed(self.seed, self.task, self.q["question"], "online", stream, i)

    def draw(self, context, limit, stream, i=0):
        if limit < 1:
            raise ValueError("No generation budget left")
        ids, done = self.backend.generate(list(context), limit, self.key(stream, i))
        ids = list(ids)
        if not 0 < len(ids) <= limit or (len(ids) < limit and not done):
            raise ValueError("Backend must return only generated tokens and flag early termination")
        return ids, bool(done)

    def observe(self, width=2):
        """Score a pre-answer pair. Additional branches are training-only."""
        if self.finished:
            self.observations = dict(current_status="prefix_finished", auxiliary_status="prefix_finished")
            return None
        context = self.prompt + self.prefix
        scores = []
        for i in range(width):
            ids, done = self.draw(context, self.spec.depths[-1], "observation", i)
            if i == 0:
                self.current, self.current_done = ids, done
            elif i == 1:
                self.auxiliary = ids
            # A live window need not yet contain an answer marker. For completed
            # branches require an adapter that can establish the answer boundary.
            score = getattr(self.backend, "score_completed", None) if done else self.backend.score
            value = None if score is None else score(context, ids, self.spec.depths)
            scores.append(value)
            if i < 2:
                field = "current_status" if i == 0 else "auxiliary_status"
                state = "completed" if done else "window"
                self.observations[field] = state + ("_unscored" if value is None else "_scored")
        if any(s is None for s in scores):
            return None
        values = np.asarray(scores, dtype=float)
        if values.shape != (width, 2) or not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
            raise ValueError("Expected a pair of failure probabilities per branch")
        return values

    def label_rate(self, draws):
        """Independent supervision from the prefix, used only on readout training questions."""
        failures = 0
        for i in range(draws):
            tail, _ = self.draw(self.prompt + self.prefix, self.spec.cap - len(self.prefix), "label", i)
            failures += int(not self.backend.correct(self.q, self.prefix + tail))
        return failures / draws

    def finish(self, restart):
        """Charge all tokens generated by this policy, counting shared context only once."""
        first = self.prefix + self.current
        spent = len(first) + len(self.auxiliary)
        remaining = self.spec.cap - spent
        if restart:
            answer, _ = self.draw(self.prompt, remaining, "restart")
            extra = len(answer)
        elif self.current_done:
            answer, extra = first, 0
        else:
            suffix, _ = self.draw(self.prompt + first, remaining, "continue")
            answer, extra = first + suffix, len(suffix)
        return dict(correct=int(self.backend.correct(self.q, answer)), tokens=spent + extra,
                    prefix_tokens=len(self.prefix), current_tokens=len(self.current),
                    auxiliary_tokens=len(self.auxiliary), continuation_tokens=0 if restart else extra,
                    restart_tokens=extra if restart else 0,
                    discarded_tokens=len(first) if restart else 0, restarted=restart)

    def single(self):
        answer, _ = self.draw(self.prompt, self.spec.cap, "prefix")
        return dict(correct=int(self.backend.correct(self.q, answer)), tokens=len(answer),
                    prefix_tokens=0, current_tokens=0, auxiliary_tokens=0,
                    continuation_tokens=len(answer), restart_tokens=0, discarded_tokens=0,
                    restarted=False)


def fit_readouts(backend, task, questions, settings):
    """Fit M and T on identical branches and independent continuation labels."""
    grid = [tuple(pair) for pair in settings["readout_grid"]]
    observations, rates, groups = [], [], []
    for question in questions:
        run = Attempt(backend, task, question, settings["training_seed"])
        scores = run.observe(settings["fit_k"])
        if scores is not None:
            observations.append(scores)
            rates.append(run.label_rate(settings["label_draws"]))
            groups.append(question["outer_fold"])
    if len(set(groups)) < 2:
        raise ValueError("Readout fitting needs eligible questions in at least two training folds")
    x, y, group = np.stack(observations), np.array(rates), np.array(groups)
    weights = np.ones(len(y))
    endpoint = x[:, :, -1].mean(axis=1)
    readers, info = {}, {}
    for arm in ("M", "T"):
        validation = np.empty((len(grid), len(y)))
        for held in sorted(set(groups)):
            keep = group != held
            scores = x[keep]
            geometry = Geometry(scores, arm)
            for index, pair in enumerate(grid):
                reader = Readout(arm, pair).fit(scores, y[keep], weights[keep], geometry)
                validation[index, ~keep] = reader.raw(x[~keep])
        selected, alpha = select(y, weights, endpoint, validation)
        readers[arm] = Readout(arm, grid[selected]).fit(x, y, weights)
        readers[arm].alpha = alpha
        info[arm] = dict(beta=grid[selected][0], ridge=grid[selected][1], alpha=float(alpha),
                         fit_questions=len(questions), eligible_fit=len(y))
    return readers, info


def risks(run, readers):
    scores = run.observe()
    if scores is None:
        return {arm: None for arm in readers}
    return {arm: float(model.predict(scores[None])[0]) for arm, model in readers.items()}


def tune(backend, task, questions, readers, settings):
    """Only threshold-training questions may expose outcomes under both actions."""
    candidates = settings["thresholds"]
    outcomes = []
    for question in questions:
        run = Attempt(backend, task, question, settings["training_seed"])
        scores = risks(run, readers)
        keep = run.finish(False)
        retry = run.finish(True) if scores["M"] is not None else keep
        outcomes.append((scores, keep, retry))
    eligible = sum(s["M"] is not None for s, _, _ in outcomes)
    if not eligible:
        raise ValueError("No threshold-training questions reached a usable observation")
    cutoffs = {}
    tie = settings["threshold_tie_break"]
    for arm in readers:
        def objective(threshold):
            chosen = [retry if s[arm] is not None and s[arm] > threshold else keep
                      for s, keep, retry in outcomes]
            return (-sum(r["correct"] for r in chosen), sum(r[tie] for r in chosen), -threshold)
        cutoffs[arm] = min(candidates, key=objective)
    return cutoffs, eligible


def evaluate_one(backend, task, question, seed, readers, thresholds, settings):
    run = Attempt(backend, task, question, seed)
    coin = Random(run.key("coin")).random() < settings["random_restart_probability"]
    # Freeze both guided actions before generating either continuation or grading an answer.
    early_random = settings["random_observation"] == "prefix"
    random_run = None
    if early_random:
        from copy import copy
        random_run = copy(run)
    scores = risks(run, readers)
    decisions = {arm: score is not None and score > thresholds[arm] for arm, score in scores.items()}
    if not early_random:
        decisions["random"] = coin and not run.finished
    index = dict(question=question["question"], outer_fold=question["outer_fold"], seed=seed)
    rows = [dict(**index, policy=POLICIES["single"], **run.single())]
    if early_random:
        rows.append(dict(**index, policy=POLICIES["random"], **random_run.finish(coin and not run.finished)))
    # Identical actions from the same observation share the exact same sampled tokens.
    completed = {restart: run.finish(restart) for restart in sorted(set(decisions.values()))}
    for arm, restart in decisions.items():
        observations = run.observations if arm in readers else {}
        rows.append(dict(**index, policy=POLICIES[arm], risk=scores.get(arm),
                         threshold=thresholds.get(arm), **observations, **completed[restart]))
    return rows


def run_online(task, settings, questions, build):
    """Run one training-only calibration and held-out evaluation per question fold."""
    design = DESIGNS[task]
    if settings["task"] != task or settings.get("model") != design.model:
        raise ValueError(f"Declare {design.model} as the online generator for {task}")
    if len(questions) != design.questions:
        raise ValueError(f"Appendix J.7 requires {design.questions} questions for {task}")
    if type(settings["training_seed"]) is not int:
        raise ValueError("Specify an integer training seed")
    seeds = settings["seeds"]
    if (not seeds or not all(type(i) is int for i in seeds) or len(set(seeds)) != len(seeds)
            or (task == "strategyqa" and len(seeds) < 2)):
        raise ValueError("Supply distinct integer seeds, including multiple seeds for StrategyQA")
    if settings["random_observation"] not in ("prefix", "pair") or not 0 <= settings["random_restart_probability"] <= 1:
        raise ValueError("Specify the random policy's decision point and probability")
    if settings["threshold_tie_break"] not in ("tokens", "restarted"):
        raise ValueError("Threshold accuracy ties use tokens or restarted")
    if not settings["thresholds"] or not all(0 <= x <= 1 for x in settings["thresholds"]):
        raise ValueError("Supply a nonempty threshold grid in [0, 1]")
    if (type(settings["fit_k"]) is not int or settings["fit_k"] not in (2, 10)
            or type(settings["label_draws"]) is not int or settings["label_draws"] < 1):
        raise ValueError("Specify fit_k (2 or 10) and a positive number of independent label draws")
    grid = settings["readout_grid"]
    if not grid or not all(len(p) == 2 and all(np.isfinite(v) and v > 0 for v in p) for p in grid):
        raise ValueError("Supply positive pairs of squared bandwidth multiplier and ridge penalty")
    rows, calibration = [], []
    for fold, scorer, train, validation, test in partitions(questions, settings["splits"]):
        backend = build(task, settings["backend"])
        backend.prepare(fold, scorer)
        readers, info = fit_readouts(backend, task, train, settings)
        thresholds, eligible = tune(backend, task, validation, readers, settings)
        for arm, threshold in thresholds.items():
            calibration.append(dict(outer_fold=fold, arm=arm, threshold=threshold,
                                    scorer_questions=len(scorer), tune_questions=len(validation),
                                    eligible_tune=eligible, test_questions=len(test), **info[arm]))
        for question in test:
            for seed in seeds:
                rows.extend(evaluate_one(backend, task, question, seed, readers, thresholds, settings))
        del backend
    records = pd.DataFrame(rows)
    by_seed = records.groupby(["seed", "policy"], sort=False).agg(
        questions=("question", "nunique"), accuracy_pct=("correct", "mean"),
        tokens=("tokens", "mean"), restart_rate=("restarted", "mean")).reset_index()
    by_seed["accuracy_pct"] *= 100
    report = by_seed.groupby("policy")[["accuracy_pct", "tokens", "restart_rate"]].mean()
    report["questions"] = len(questions)
    report["seeds"] = len(seeds)
    report["task"] = task
    report["model"] = settings["model"]
    return records, pd.DataFrame(calibration), by_seed, report.reindex(POLICIES.values()).reset_index()

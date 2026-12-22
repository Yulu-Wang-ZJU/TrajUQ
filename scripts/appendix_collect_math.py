"""Collect ten MATH-500 branches and independent labels from supplied pre-answer prefixes."""
import argparse
import csv
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np

from trajuq.appendix_math import FOLD_KEYS, MODELS, validate_math_folds
from trajuq.collection.broad_config import deterministic_branch_seed
from trajuq.online_backend import local_callable

DEPTHS = (16, 64)


def collect_one(engine, q, config, score, *, observations=None):
    prompt, prefix = q["prompt_ids"], q["prefix_ids"]
    if (not prompt or not prefix or not engine.decode(prefix).strip()
            or config["backend"]["marker"] in engine.decode(prefix)):
        raise ValueError("A nonempty prompt and a pre-answer reasoning prefix are required")
    context = prompt + prefix

    def sample(pool, i):
        seed = deterministic_branch_seed(config["seed"], "math500", q["question"],
                                         "pre_answer", pool, i)
        branch, _ = engine.generate(context, config["max_new_tokens"], seed)
        return branch

    states, failures, rewards = [], [], []
    for i in range(10):
        branch = sample("feature", i)
        observed = engine.observable(prefix, branch, DEPTHS[-1])
        if not observed or len(observed) > DEPTHS[-1] or list(observed) != list(branch[:len(observed)]):
            raise ValueError(f"No pre-answer state for question {q['question']}, slot {i}")
        pair = np.asarray(engine.states(context, observed, DEPTHS))
        if pair.ndim != 2 or pair.shape[0] != len(DEPTHS):
            raise ValueError("Return one hidden-state vector for each of depths 16 and 64")
        states.append(pair)
        if observations is not None:
            # Keep the bounded, pre-answer IDs only. A later fold-specific scorer
            # can use the same slot at both depths without regenerating the branch.
            observations.append([int(token) for token in observed])
        if score is not None:
            # A frozen PRM adapter receives only the visible text at each depth.
            rewards.append([score(engine.decode(context + observed[:h])) for h in DEPTHS])
        failures.append(int(not engine.correct(q, prefix + branch)))
    count = config["label_draws"]
    labels = sum(int(not engine.correct(q, prefix + sample("label", j))) for j in range(count))
    row = {k: q[k] for k in ["question", *FOLD_KEYS]}
    return dict(**row, failures=labels, count=count), np.stack(states), failures, rewards


def save_rewards(out, values, meta):
    records = [item for question in values for pair in question for item in pair]
    fields = set(records[0])
    if fields not in ({"scalar"}, {"levels", "quantiles"}, {"scalar", "levels", "quantiles"}):
        raise ValueError("Return scalar and/or the levels and quantiles of a frozen external scorer")
    if any(set(r) != fields for r in records):
        raise ValueError("Use the same scorers for every observed branch")
    if "scalar" in fields:
        scalar = np.asarray([r["scalar"] for r in records], dtype=float)
        np.save(out / "scalar.npy", scalar.reshape(500, 10, 2))
        meta["scalar_scope"] = "external"
    if "quantiles" in fields:
        levels = np.asarray(records[0]["levels"], dtype=float)
        if levels.ndim != 1 or len(levels) < 2 or levels[0] != 0 or levels[-1] != 1:
            raise ValueError("Use an integration grid spanning [0,1] for the collector")
        if any(not np.array_equal(levels, r["levels"]) for r in records):
            raise ValueError("Quantile levels must be common to all observations")
        q = np.stack([r["quantiles"] for r in records]).astype(float)
        np.savez(out / "condot.npz", levels=levels, quantiles=q.reshape(500, 10, 2, len(levels)))
        meta["condot_scope"] = "external"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prefixes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", default="trajuq.online_backend:LocalGenerator")
    parser.add_argument("--prm", help="Trusted module:factory for externally frozen PRMs")
    parser.add_argument("--save-observations", action="store_true",
                        help="Save local pre-answer token IDs for later split-specific PRM scoring")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")
    cfg = json.loads(args.config.read_text(encoding="utf8"))
    if (cfg["model"] not in MODELS or type(cfg["seed"]) is not int
            or any(type(cfg[k]) is not int or cfg[k] < 1 for k in ("label_draws", "max_new_tokens"))):
        parser.error("Specify a study generator, integer seed, positive label count and generation limit")
    with args.prefixes.open(encoding="utf8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    if (len(questions) != 500 or any(not isinstance(q, dict) or not isinstance(q.get("question"), str)
                                     or not q["question"].strip() for q in questions)
            or len({q["question"] for q in questions}) != 500):
        parser.error("Supply the 500 distinct MATH-500 prefixes")
    for q in questions:
        if q.get("reference_answer") is None:
            parser.error(f"Missing reference_answer for {q['question']}")
        for key in ("prompt_ids", "prefix_ids"):
            tokens = q.get(key)
            if (not isinstance(tokens, list) or not tokens
                    or any(type(token) is not int or token < 0 for token in tokens)):
                parser.error(f"Expected a nonempty list of token IDs in {key} for {q['question']}")
    try:
        validate_math_folds(questions)
    except ValueError as exc:
        parser.error(str(exc))
    engine = local_callable(args.backend)("math500", cfg["backend"])
    score = local_callable(args.prm)(cfg["prm"]) if args.prm else None
    args.out.mkdir(parents=True)
    meta = dict(model=cfg["model"], dataset="math500", depths=DEPTHS, seed=cfg["seed"],
                max_new_tokens=cfg["max_new_tokens"], label_draws=cfg["label_draws"],
                backend=args.backend, prm=args.prm)
    states = None
    failures = np.empty((len(questions), 10), dtype=np.uint8)
    rewards = []
    observation_file = args.out / "observations.jsonl"
    meta["observation_file"] = observation_file.name if args.save_observations else None
    with (
        (args.out / "rows.csv").open("x", encoding="utf8", newline="") as stream,
        (observation_file.open("x", encoding="utf8") if args.save_observations else nullcontext()) as log,
    ):
        writer = csv.DictWriter(stream, fieldnames=["question", *FOLD_KEYS, "failures", "count"])
        writer.writeheader()
        for i, question in enumerate(questions):
            slots = [] if log is not None else None
            row, x, failures[i], reward = collect_one(engine, question, cfg, score, observations=slots)
            if log is not None:
                log.write(json.dumps(dict(question=row["question"], observed_ids=slots)) + "\n")
            if states is None:
                states = np.lib.format.open_memmap(args.out / "states.npy", mode="w+", dtype="float32",
                                                    shape=(len(questions), 10, 2, x.shape[-1]))
            states[i] = x
            writer.writerow(row)
            if score is not None:
                rewards.append(reward)
    states.flush()
    np.save(args.out / "branch_failure.npy", failures)
    if rewards:
        save_rewards(args.out, rewards, meta)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

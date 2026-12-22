"""Collect one model/task node while keeping completion grading out of state extraction."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from .broad_config import BroadValidationConfig, deterministic_branch_seed
from .broad_generation_utils import build_prefix_records, multi_horizon_positions
from .task_adapters import get_task_adapter


DEPTHS = [8, 16, 32, 64]
MARKER = "Final Answer:"


def branch_ids():
    """Read the ordered feature A slots used for nested branch budgets."""
    result = {}
    with Path(__file__).with_name("branch_ids.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            pair = row["question"], row["position"]
            ids = [int(row[f"slot{i}"]) for i in range(10)]
            if pair in result or len(set(ids)) != 10 or not set(ids) <= set(range(20)):
                raise ValueError(f"Invalid feature partition for {pair}")
            result[pair] = ids
    return result


def preanswer(engine, ids, policy="strict"):
    """Find the first marker by decoding prefixes of the original generated IDs."""
    text = engine.decode(ids)
    reason = None
    marker_count = text.count(MARKER)
    if marker_count != 1:
        reason = f"expected one literal {MARKER!r} marker, found {marker_count}"
    else:
        prefix = text[:text.index(MARKER)]
        lo, hi = 0, len(ids)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if len(engine.decode(ids[:mid])) <= len(prefix):
                lo = mid
            else:
                hi = mid - 1
        # Exclude a token that spans both reasoning and the marker. Decoded
        # prefixes can end in an incomplete UTF-8 byte sequence.
        while lo and not prefix.startswith(engine.decode(ids[:lo])):
            lo -= 1
        if lo and engine.decode(ids[:lo]).strip():
            return ids[:lo]
        reason = "empty pre-answer segment"
    if policy == "prefix-fallback":
        return []
    raise ValueError(reason)


def observe(engine, prefix, observed):
    """Use the last available pre-marker state at each requested depth."""
    ids = prefix + observed[:max(DEPTHS)]
    info = multi_horizon_positions(len(prefix), len(ids), DEPTHS)
    return engine.states(ids, [info[h]["position"] for h in DEPTHS])


def make_prefixes(engine, question, task, cfg, policy):
    key = question["source_key"]
    prompt = get_task_adapter(task).build_prompt(question["question"], context=question.get("context"))
    prompt_ids = engine.encode(prompt)
    anchor_seed = deterministic_branch_seed(cfg.base_seed, task, key, "ANCHOR", "anchor", 0)
    anchor, _, _ = engine.sample(prompt_ids, anchor_seed)
    try:
        usable = preanswer(engine, anchor, policy)
    except ValueError as e:
        raise ValueError(f"{task}/{key}/anchor (seed={anchor_seed}, tokens={len(anchor)}): {e}. "
                         "See docs/collection.md for strict boundary diagnostics.") from e
    if usable:
        prefixes = build_prefix_records(prompt_ids, prompt_ids + anchor, list(cfg.prefix_fractions),
                                        preanswer_length=len(usable))
    else:
        prefixes = [{"prefix_name": f"P{round(100 * frac):03d}", "prefix_token_ids": prompt_ids}
                    for frac in cfg.prefix_fractions]
    return prompt, len(prompt_ids), prefixes, not usable


def sample_row(engine, cfg, task, question, prompt, prompt_length, site, ids_a, policy):
    key, name = question["source_key"], site["prefix_name"]
    adapter = get_task_adapter(task)
    ids = site["prefix_token_ids"]
    current = engine.states(ids, [len(ids) - 1])[0]
    base = ids[prompt_length:]
    outcomes, features, a_records, b_records = {}, {}, [], []
    failures = valid_labels = unparsed = 0
    for group, count in [("feature", cfg.feature_continuations), ("label", cfg.label_continuations)]:
        seeds = [deterministic_branch_seed(cfg.base_seed, task, key, name, group, b)
                 for b in range(count)]
        if (task == "triviaqa" and name == "P025" and group == "feature"
                and hasattr(engine, "samples_with_entropy")):
            samples = engine.samples_with_entropy(ids, seeds, True, ids_a)
        else:
            samples = ((sample, None) for sample in engine.samples(
                ids, seeds, likelihood=(group == "feature")))
        for b, (sample, entropy) in zip(range(count), samples, strict=True):
            generated, mean_nll, h64 = sample
            if group == "feature" and b in ids_a:
                try:
                    usable = preanswer(engine, generated, policy)
                except ValueError as e:
                    raise ValueError(
                        f"{task}/{key}/{name}/feature A branch {b} "
                        f"(seed={seeds[b]}, tokens={len(generated)}): {e}. "
                        "See docs/collection.md for strict boundary diagnostics."
                    ) from e
                features[b] = (observe(engine, ids, usable), len(usable), len(generated), h64)
            # Grade the complete answer only after determining the observable states.
            text = engine.decode(base + generated)
            parsed = adapter.parse_prediction(text)
            failure = int(not adapter.is_correct(text, question["gold_answer"]))
            if group == "label":
                failures += failure
                valid_labels += int(parsed.format_valid)
                # A terminal-line fallback can yield an answer even when the format is invalid.
                unparsed += int(parsed.normalized_answer is None)
                continue
            record = dict(branch_id=b, normalized_answer=parsed.normalized_answer,
                          format_valid=parsed.format_valid, parse_source=parsed.parse_source,
                          gen_len=len(generated), mean_nll=mean_nll, sequence_nll=mean_nll * len(generated))
            if b in ids_a:
                outcomes[b] = failure
                if entropy is not None:
                    record["mean_token_entropy"] = entropy
                a_records.append(record)
            else:
                b_records.append(record)
    states, costs, raw_lengths, nll = zip(*(features[b] for b in ids_a))
    a_records.sort(key=lambda r: ids_a.index(r["branch_id"]))
    responses = dict(question=key, position=name, prompt=prompt, prefix=engine.decode(base),
                     responses=b_records, feature_responses=a_records)
    return dict(current=current, states=np.stack(states), branch_failure=[outcomes[b] for b in ids_a],
                costs=costs, raw_lengths=raw_lengths, ln_nll=nll), failures, valid_labels, unparsed, responses


def collect(engine, config, task, questions, out, model, *, is_smoke=False, policy="strict"):
    cfg = BroadValidationConfig.from_dict(config)
    if (task not in cfg.datasets or cfg.feature_continuations != 20 or cfg.label_continuations != 10
            or cfg.prefix_fractions != (0.10, 0.25, 0.50, 0.75, 0.90)
            or list(cfg.horizons) != DEPTHS or policy not in ("strict", "prefix-fallback")):
        raise ValueError("Expected the QA protocol with 20 feature and 10 label continuations")
    mapping = branch_ids()
    keys = [row["source_key"] for row in questions]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Expected distinct questions")
    names = [f"P{round(100 * f):03d}" for f in cfg.prefix_fractions]
    n = len(keys) * len(names)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    protocol = {"collection_protocol": "qa-b1-v1",
                "anchor_sites": "generated_length_capped_before_marker",
                "generation": getattr(engine, "generation_rules", None)}
    parameters = json.dumps([protocol, config, task, model, policy, is_smoke, questions,
                             [mapping[k, s] for k in keys for s in names]], sort_keys=True)
    run_id = hashlib.sha256(parameters.encode("utf8")).hexdigest()
    progress = out / "progress.json"
    if (out / "meta.json").exists():
        raise FileExistsError("Node already complete. Use a fresh output directory.")
    if progress.is_file():
        saved = json.loads(progress.read_text(encoding="utf8"))
        if saved["run_id"] != run_id:
            raise ValueError("Cannot resume a different configuration in the same directory")
    elif any(out.iterdir()):
        raise FileExistsError("Expected a fresh output directory")
    else:
        # run_id is reproducible across identical settings. Every fresh collection
        # gets its own instance ID, which is preserved by progress checkpoints.
        saved = dict(run_id=run_id, collection_id=uuid4().hex, completed=0,
                     anchor_fallbacks=0, branch_fallbacks=0, offsets={}, label_schema="parse-counts-v1")
        progress.write_text(json.dumps(saved), encoding="utf8")
    start = saved["completed"]
    arrays = {}

    def write_record(name, values, header=None):
        # Discard only the uncommitted tail of this run on restart.
        offset = saved["offsets"].get(name, 0)
        path = out / name
        with path.open("r+" if offset else "w", encoding="utf8", newline="") as fp:
            if offset:
                if path.stat().st_size < offset:
                    raise ValueError(f"Truncated checkpoint: {name}")
                fp.seek(offset)
                fp.truncate()
            if header is None:
                fp.write(json.dumps(values, allow_nan=False) + "\n")
            else:
                writer = csv.writer(fp)
                if offset == 0:
                    writer.writerow(header)
                writer.writerow(values)
            saved["offsets"][name] = fp.tell()

    def append(index, values, failures, valid_labels, unparsed, responses, anchor_fallback):
        for field, value in values.items():
            value = np.asarray(value)
            path = out / f"{field}.npy"
            if field not in arrays:
                dtype = {"branch_failure": "uint8", "raw_lengths": "int32", "costs": "int32",
                         "ln_nll": "float64"}.get(field, "float32")
                arrays[field] = np.lib.format.open_memmap(
                    path, mode="r+" if start else "w+", dtype=dtype, shape=(n, *value.shape))
            arrays[field][index] = value
        # Commit only after all arrays and response records for this row exist.
        for array in arrays.values():
            array.flush()
        rowkey = [responses["question"], responses["position"]]
        if rowkey != [keys[index // len(names)], names[index % len(names)]]:
            raise ValueError(f"Row identity mismatch at {index}")
        write_record("rows.csv", rowkey, ["question", "position"])
        # Resume older partial collections with their original CSV header.
        fields = ["question", "position", "failures", "count", "format_valid_count"]
        labels = [*rowkey, failures, cfg.label_continuations, valid_labels]
        if saved.get("label_schema") == "parse-counts-v1":
            fields.append("unparsed_count")
            labels.append(unparsed)
        write_record("labels.csv", labels, fields)
        write_record("responses.jsonl", responses)
        saved["completed"] = index + 1
        saved["anchor_fallbacks"] += int(anchor_fallback)
        saved["branch_fallbacks"] += int(np.count_nonzero(np.asarray(values["costs"]) == 0))
        tmp = out / "progress.tmp"
        tmp.write_text(json.dumps(saved), encoding="utf8")
        tmp.replace(progress)

    for i, q in enumerate(questions):
        if (i + 1) * len(names) <= start:
            continue
        prompt, length, prefixes, fallback = make_prefixes(engine, q, task, cfg, policy)
        for j, site in enumerate(prefixes):
            index = i * len(names) + j
            if index < start:
                continue
            ids_a = mapping[q["source_key"], site["prefix_name"]]
            output = sample_row(engine, cfg, task, q, prompt, length, site, ids_a, policy)
            append(index, *output, fallback and j == 0)

    meta = dict(model=model, dataset=task, is_smoke=is_smoke, rows=n, questions=len(questions),
                horizons=DEPTHS, boundary=policy, config=config, **protocol, **saved)
    tmp = out / "meta.tmp"
    tmp.write_text(json.dumps(meta, indent=2), encoding="utf8")
    tmp.replace(out / "meta.json")
    return meta

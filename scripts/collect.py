"""Collect and pack one QA task with a local checkpoint or an offline smoke fixture."""
import argparse
import json
from pathlib import Path

from scripts.prepare_questions import ROOT, prepare
from trajuq.collection.engines import HuggingFaceEngine, SmokeEngine
from trajuq.collection.node import collect


def smoke_subset(questions):
    """Pick five questions per outer fold, in the public subset order."""
    with (ROOT / "dataset/questions.jsonl").open(encoding="utf8") as f:
        folds = {q["source_key"]: q["question_fold_ids"]["outer_fold"] for q in map(json.loads, f)}
    selected, counts = [], [0] * 5
    for question in questions:
        group = folds[question["source_key"]]
        if counts[group] < 5:
            counts[group] += 1
            selected.append(question)
    if counts != [5] * 5:
        raise ValueError("Smoke fixture requires five questions per fold")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", choices=("strategyqa", "mmlu_pro", "triviaqa"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--checkpoint", type=Path, help="Local directory of the configured checkpoint")
    parser.add_argument("--smoke", action="store_true", help="StrategyQA only, deterministic synthetic responses and states")
    parser.add_argument("--boundary", choices=("strict", "prefix-fallback"), default="strict")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf8"))
    family, size = args.config.stem.rsplit("_", 1)
    model = family + "-" + size.upper()
    questions = prepare()[args.dataset]["questions"]
    if args.smoke:
        if args.dataset != "strategyqa" or args.checkpoint or model != "Qwen2.5-7B":
            parser.error("Use configs/Qwen2.5_7b.json and StrategyQA for the offline fixture")
        questions = smoke_subset(questions)
        engine = SmokeEngine()
    else:
        if args.checkpoint and not args.checkpoint.is_dir():
            parser.error("--checkpoint must point to a local model directory")
        if args.checkpoint:
            config["model_name"] = str(args.checkpoint.resolve())
        engine = HuggingFaceEngine(config, args.dataset, args.local_files_only)
    meta = collect(engine, config, args.dataset, questions, args.out, model,
                   is_smoke=args.smoke, policy=args.boundary)
    print(f"{args.out}: {meta['rows']} prefixes, is_smoke={meta['is_smoke']}")


if __name__ == "__main__":
    main()

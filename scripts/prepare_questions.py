"""Rebuild the three collection manifests from the public question subset."""
import argparse
import csv
import json
from pathlib import Path
from trajuq.collection.broad_config import BroadValidationConfig
from trajuq.collection.run_broad_prefix_continuations import _validate_selection_manifest
from trajuq.collection.task_adapters import get_task_adapter

ROOT = Path(__file__).resolve().parents[1]


def prepare():
    with (ROOT / "dataset/collection_splits.csv").open(encoding="utf8") as f:
        split = {r["source_key"]: r["analysis_split"] for r in csv.DictReader(f)}
    groups = {}
    with (ROOT / "dataset/questions.jsonl").open(encoding="utf8") as f:
        for line in f:
            item = json.loads(line)
            task = item["task"]
            context = json.dumps(item["options"], ensure_ascii=False) if task == "mmlu_pro" else None
            row = dict(qid=str(item["original_id"]), question=item["question_text"],
                       context=context, source_key=item["source_key"],
                       analysis_split=split[item["source_key"]], gold_answer=str(item["reference_answer"]))
            prompt = get_task_adapter(task).build_prompt(row["question"], context=context)
            if "Final Answer:" not in prompt:
                raise ValueError("Missing answer marker instruction")
            groups.setdefault(task, dict(dataset=task, questions=[]))["questions"].append(row)
    for path in sorted((ROOT / "configs").glob("*.json")):
        config = BroadValidationConfig.from_dict(json.loads(path.read_text(encoding="utf8")))
        for name in config.datasets:
            _validate_selection_manifest(groups[name], config, name)
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifests = prepare()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, manifest in manifests.items():
        with (args.out / (name + ".json")).open("x", encoding="utf8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        print(name, len(manifest["questions"]))

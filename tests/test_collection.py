import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.prepare_questions import ROOT, prepare
from scripts.collect import smoke_subset
from trajuq.appendix_math import validate_math_folds
from trajuq.collection.engines import SmokeEngine
from trajuq.collection.node import branch_ids, collect, observe, preanswer
from trajuq.crossfit import check_collection_scope
from trajuq.reporting import check_manifests


class TestCollection(unittest.TestCase):
    def test_math_fold_assignments(self):
        rows = [dict(outer_fold=o, **{f"inner{i}": -1 if i == o else group for i in range(5)})
                for o in range(5) for group in range(5)]
        validate_math_folds(rows)
        for changes in ({"inner0": 0}, {"inner1": -1}, {"outer_fold": "0"}):
            with self.assertRaises(ValueError):
                validate_math_folds([{**rows[0], **changes}, *rows[1:]])
        with self.assertRaises(ValueError):
            validate_math_folds(rows[:20])

    def test_boundary(self):
        engine = SmokeEngine()
        prefix = engine.encode("Use Final Answer: at the end. Think.")
        tail = engine.encode("abc\nFinal Answer: yes")
        usable = preanswer(engine, tail)
        self.assertEqual(engine.decode(usable), "abc\n")
        grid = observe(engine, prefix, usable)
        np.testing.assert_array_equal(grid, engine.states(prefix + usable, [len(prefix) + 3] * 4))
        for txt in ("no marker", "Final Answer: yes", "x Final Answer: no Final Answer: yes"):
            with self.assertRaises(ValueError):
                preanswer(engine, engine.encode(txt))
            self.assertEqual(preanswer(engine, engine.encode(txt), "prefix-fallback"), [])
        # One token covers both the reasoning and the start of the marker.
        class Pieces:
            @staticmethod
            def decode(ids):
                return "".join(["abc", " end\nFinal", " Answer:", " yes"][i] for i in ids)
        self.assertEqual(preanswer(Pieces(), [0, 1, 2, 3]), [0])
        np.testing.assert_array_equal(observe(engine, prefix, []),
                                      engine.states(prefix, [len(prefix) - 1] * 4))

    def test_partition_and_resume(self):
        class Interrupt(SmokeEngine):
            calls = 0
            def sample(self, prefix, seed, likelihood=False):
                self.calls += 1
                if self.calls == 35:
                    raise RuntimeError("interrupted")
                return super().sample(prefix, seed, likelihood)

        cfg = json.loads((ROOT / "configs/Qwen2.5_7b.json").read_text())
        questions = smoke_subset(prepare()["strategyqa"]["questions"])[:1]
        mapping = branch_ids()
        self.assertEqual(len(mapping), 2700)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "resume"
            ref = Path(tmp) / "clean"
            def run(engine, target):
                return collect(engine, cfg, "strategyqa", questions, target, "Qwen2.5-7B",
                               is_smoke=True)
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                run(Interrupt(), out)
            self.assertFalse((out / "meta.json").exists())
            first_id = json.loads((out / "progress.json").read_text(encoding="utf8"))["collection_id"]
            resumed = run(SmokeEngine(), out)
            clean = run(SmokeEngine(), ref)
            self.assertEqual(first_id, resumed["collection_id"])
            self.assertNotEqual(first_id, clean["collection_id"])
            self.assertEqual(resumed["run_id"], clean["run_id"])
            for f in ref.iterdir():
                if f.name in ("progress.json", "meta.json"):
                    expected = json.loads(f.read_text(encoding="utf8"))
                    actual = json.loads((out / f.name).read_text(encoding="utf8"))
                    self.assertEqual(expected.pop("collection_id"), clean["collection_id"])
                    self.assertEqual(actual.pop("collection_id"), first_id)
                    self.assertEqual(expected, actual, f.name)
                else:
                    self.assertEqual(f.read_bytes(), (out / f.name).read_bytes(), f.name)
            with self.assertRaises(FileExistsError):
                run(SmokeEngine(), out)
            with (out / "labels.csv").open(encoding="utf8") as f:
                labels = list(csv.DictReader(f))
            self.assertEqual([int(r["count"]) for r in labels], [10] * 5)
            self.assertEqual([int(r["unparsed_count"]) for r in labels], [0] * 5)
            self.assertEqual(np.load(out / "states.npy").shape, (5, 10, 4, 48))
            self.assertTrue((np.load(out / "costs.npy") < np.load(out / "raw_lengths.npy")).all())
            for line in (out / "responses.jsonl").read_text().splitlines():
                record = json.loads(line)
                a = [b["branch_id"] for b in record["feature_responses"]]
                b = [b["branch_id"] for b in record["responses"]]
                self.assertEqual(a, mapping[record["question"], record["position"]])
                self.assertEqual(sorted(a + b), list(range(20)))
                self.assertNotIn("failures", record)

    def test_label_extraction_is_separate_from_format(self):
        class MixedLabels(SmokeEngine):
            def samples(self, prefix, seeds, likelihood):
                if likelihood:
                    yield from super().samples(prefix, seeds, likelihood)
                else:
                    for text in ["???", "yes", "no", "Final Answer: yes", "Final Answer: no"] * 2:
                        yield self.encode("\n" + text), None, None

        cfg = json.loads((ROOT / "configs/Qwen2.5_7b.json").read_text())
        question = smoke_subset(prepare()["strategyqa"]["questions"])[0]
        with tempfile.TemporaryDirectory() as tmp:
            collect(MixedLabels(), cfg, "strategyqa", [question], tmp, "Qwen2.5-7B", is_smoke=True)
            with (Path(tmp) / "labels.csv").open(encoding="utf8") as f:
                row = next(csv.DictReader(f))
            self.assertEqual(int(row["unparsed_count"]), 2)
            self.assertEqual(int(row["format_valid_count"]), 4)
            self.assertEqual(int(row["failures"]), 6)

    def test_collection_identity(self):
        def node(task, collection_id=None):
            meta = dict(boundary="strict", collection_protocol="qa-b1-v1", run_id="configured")
            if collection_id is not None:
                meta["collection_id"] = collection_id
            return SimpleNamespace(model="model", dataset=task, path=Path(task), meta=meta)

        original = node("strategyqa", "instance-A")
        repeat = node("strategyqa", "instance-B")
        older = node("triviaqa")
        with self.assertWarnsRegex(UserWarning, "lack collection_id"):
            check_collection_scope([older])
        with self.assertRaisesRegex(ValueError, "legacy"):
            check_collection_scope([original, older])
        with self.assertRaisesRegex(ValueError, "distinct"):
            check_collection_scope([original, node("triviaqa", "instance-A")])

        with tempfile.TemporaryDirectory() as tmp:
            for filename in ("run.json", "selection.json"):
                path = Path(tmp) / filename.split(".")[0]
                path.mkdir()
                if filename == "run.json":
                    (path / "COMPLETE").touch()
                entry = dict(model=original.model, dataset=original.dataset,
                             run_id=original.meta["run_id"], collection_id=original.meta["collection_id"])
                manifest = dict(nodes=[entry], folds=[0], collection_protocol="qa-b1-v1",
                                protocols=["fixed"])
                (path / filename).write_text(json.dumps(manifest), encoding="utf8")
                self.assertEqual(check_manifests([path], [original]), {0})
                with self.assertRaisesRegex(ValueError, "Different collection_id"):
                    check_manifests([path], [repeat])
                del entry["collection_id"]
                (path / filename).write_text(json.dumps(manifest), encoding="utf8")
                with self.assertRaisesRegex(ValueError, "Different collection_id"):
                    check_manifests([path], [original])
                self.assertEqual(check_manifests([path], [node("strategyqa")]), {0})

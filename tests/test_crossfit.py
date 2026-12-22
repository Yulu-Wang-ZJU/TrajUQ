"""Small numerical tests; no pretrained model downloads."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.score import evaluate
from trajuq.crossfit import Node, Fold, SCOPES
from trajuq.experiment import GRID, pool_qa_predictions, query_scores, run_fold, select_grid
from trajuq.readout import Readout
from trajuq.screening import outcome_composition


def fixture(path):
    rng = np.random.default_rng(7)
    node_dir = path / "tiny"
    node_dir.mkdir()
    (node_dir / "meta.json").write_text(json.dumps(dict(
        model="tiny", dataset="task", is_smoke=True)), encoding="utf8")
    queries = []
    for i in range(25):
        o, j = divmod(i, 5)
        queries.append(dict(source_key=f"task:{i}", task="task",
                            question_fold_ids=dict(outer_fold=o, inner_fold_ids=[
                                -1 if a == o else j for a in range(5)])))
    qfile = path / "questions.jsonl"
    qfile.write_text("".join(json.dumps(x) + "\n" for x in queries), encoding="utf8")
    rows = pd.DataFrame({"question": [q["source_key"] for q in queries], "position": "P010"})
    rows.to_csv(node_dir / "rows.csv", index=False)
    rows.assign(failures=np.arange(25) % 11, count=10).to_csv(node_dir / "labels.csv", index=False)
    np.save(node_dir / "states.npy", rng.normal(size=(25, 10, 4, 40)).astype("float32"))
    np.save(node_dir / "branch_failure.npy", rng.integers(0, 2, size=(25, 10)))
    return Node(node_dir, qfile)


class TestCrossfit(unittest.TestCase):
    def test_question_weights_across_uneven_task_subsets(self):
        folds, blocks = [], []
        for task in ("a", "a", "b"):
            rows = pd.DataFrame({"question": ["q"] * 5})
            node = SimpleNamespace(dataset=task, rows=rows)
            folds.append(SimpleNamespace(node=node, train=np.arange(5)))
            blocks.append(pd.DataFrame(dict(weight=1 / 65, O=0., M_0=1.,
                                            target=float(task == "b")), index=rows.index))
        pooled = pool_qa_predictions(folds, blocks)
        np.testing.assert_allclose(pooled.weight, [1 / 10] * 10 + [1 / 5] * 5)
        np.testing.assert_allclose(pooled.groupby(["dataset", "question"]).weight.sum(), [1., 1.])
        choice = select_grid(pooled, ("M",), GRID[:1])
        self.assertAlmostEqual(choice.iloc[0].alpha, .5)

        full = pool_qa_predictions([folds[0]] * 13, [blocks[0]] * 13)
        np.testing.assert_allclose(full.weight, 1 / 65)

    def test_outcome_denominators_and_missing_classes(self):
        rows = pd.DataFrame(dict(model=["a", "b", "a"], dataset="task", question=["x", "x", "y"],
                                 position="P010", outer_fold=0, protocol="nested", K=10, H=64,
                                 C=[6, 6, 2], n_label=10, unparsed_count=[2, 2, 0], is_smoke=True))

        def report(frame):
            table = pd.concat([frame.assign(arm=arm, prediction=risk)
                               for arm, risk in (("M", .5), ("T", .25), ("M2", .5))])
            return outcome_composition(table).set_index("outcome")

        result = report(rows)
        np.testing.assert_allclose(result.share_pct, [10., 30., 60.])
        self.assertAlmostEqual(result.loc["unparsed", "T_brier"], .75 ** 2)
        expected = .4 * (.75 ** 2 - .5 ** 2) + .6 * (.25 ** 2 - .5 ** 2)
        self.assertAlmostEqual(result.contribution_x1000.sum(), 1000 * expected)
        empty = report(rows.assign(unparsed_count=0)).loc["unparsed"]
        self.assertEqual(empty.contribution_x1000, 0.)
        self.assertTrue(np.isnan(empty.M_brier))

    def test_exclusions_and_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            node = fixture(Path(directory))
            fold = Fold(node, 0)
            self.assertEqual(len(SCOPES), 16)
            for scope in SCOPES:
                train, valid = fold.split(scope)
                self.assertFalse(set(train) & (set(fold.test) | set(valid)))
                # Mark each scope to test exactly which scores reach the inner readout.
                x = np.full((len(valid), 10, 4), SCOPES.index(scope) / 16)
                fold.set_scores(scope, valid[::-1], x)
            for h in [None, *range(5)]:
                train, valid, p, v = fold.views(h)
                self.assertFalse(set(train) & set(valid))
                expected = () if h is None else (h,)
                self.assertTrue((v == SCOPES.index(expected) / 16).all())
                for row, j in zip(p, fold.inner[train]):
                    excluded = (j,) if h is None else tuple(sorted([h, j]))
                    self.assertTrue((row == SCOPES.index(excluded) / 16).all())

    def test_outer_outcomes_do_not_affect_fitting(self):
        with tempfile.TemporaryDirectory() as directory, threadpool_limits(limits=1):
            node = fixture(Path(directory))
            pred, tuning = run_fold([node], 0, ["nested", "fixed"], True)
            self.assertEqual(len(tuning), 45)
            self.assertEqual(tuning.selected.sum(), 5)
            self.assertEqual(tuning.used_fixed.sum(), 2)
            self.assertEqual(len(evaluate(pred, [node])), 53)
            with self.assertRaises(ValueError):
                evaluate(pred.iloc[1:], [node])
            lab = pd.read_csv(node.path / "labels.csv")
            lab.iloc[5:].to_csv(node.path / "labels.csv", index=False)
            b = np.load(node.path / "branch_failure.npy")
            b[:5] = 1 - b[:5]
            np.save(node.path / "branch_failure.npy", b)
            second, selected = run_fold([node], 0, ["nested", "fixed"], True)
            pd.testing.assert_frame_equal(pred, second, check_exact=True)
            pd.testing.assert_frame_equal(tuning, selected, check_exact=True)

    def test_distribution_only_and_depths(self):
        rng = np.random.default_rng(8)
        x = rng.uniform(.2, .55, size=(12, 10, 4))
        q = query_scores(x, 2, 8)
        np.testing.assert_equal(q[:, :, 0], q[:, :, 1])
        p = query_scores(x, 10, 64)
        m = Readout("U", (1., .01)).fit(p, rng.random(12), np.ones(12))
        m.alpha = .6
        np.testing.assert_allclose(m.predict(p), m.predict(p + .1), atol=1e-10)

    def test_tie(self):
        frame = pd.DataFrame(dict(target=[0., 1.], weight=[1., 1.], O=[.2, .9]))
        for i in range(9):
            frame[f"M_{i}"] = frame.O
        out = select_grid(frame, ["M"], GRID)
        self.assertEqual(out[out.selected].candidate.item(), 0)
        self.assertEqual(out[out.selected].alpha.item(), 0.)

import tempfile
import unittest
from unittest.mock import Mock, mock_open, patch
from pathlib import Path
import numpy as np

from scripts.train_probe import score
from scripts.train_readout import predict, read_scores, DATA
from trajuq.metrics import brier
from trajuq.readout import Readout
from core.readout_core import level_and_center


class Checks(unittest.TestCase):
    def test_probe(self):
        rng = np.random.default_rng(12)
        with tempfile.TemporaryDirectory() as tmp:
            train, query = Path(tmp) / "a.npz", Path(tmp) / "b.npz"
            np.savez(train, states=rng.normal(size=(80, 40)), failure=np.arange(80) % 2,
                     weight=np.ones(80), question=np.arange(80))
            np.savez(query, states=rng.normal(size=(10, 40)), question=np.arange(80, 90))
            q = score(train, query)
            self.assertEqual(q.shape, (10,))
            self.assertTrue(np.all((q >= 0) & (q <= 1)))
            np.savez(query, states=rng.normal(size=(10, 40)), question=np.arange(10))
            with self.assertRaises(ValueError):
                score(train, query)

    def test_disjoint(self):
        a, _ = read_scores(DATA / "train_scores.npz")
        b, _ = read_scores(DATA / "test_scores.npz")
        self.assertEqual((len(a), len(b)), (720, 180))
        self.assertFalse({x[0] for x in a} & {x[0] for x in b})

    def test_kernel(self):
        rng = np.random.default_rng(2)
        X = rng.uniform(size=(15, 2, 2))
        O, U = level_and_center(X[:, :, -1], X)
        np.testing.assert_allclose(O, X[:, :, -1].mean(1))
        np.testing.assert_allclose(U.mean(1), 0, atol=1e-14)
        model = Readout("T", (1., .01)).fit(X, rng.uniform(size=15), np.ones(15))
        np.testing.assert_allclose(model.predict(X), model.predict(X[:, ::-1]), atol=1e-10)

    def test_frozen_example_reuses_each_fit(self):
        train = np.zeros((1, 10, 2))
        held = np.arange(20, dtype=float).reshape(1, 10, 2) / 20
        labels = Mock()
        labels.open = mock_open(read_data="question,position,failures,count\na,P010,2,10\n")
        readers = [Mock(), Mock()]
        with patch("scripts.train_readout.read_scores", side_effect=[
            ([("a", "P010")], train), ([("b", "P010")], held)
        ]), patch("scripts.train_readout.Readout", side_effect=readers):
            _, output = predict("train", labels, "held", 10, frozen=True)
        self.assertEqual(set(output), {"M_k10", "T_k10", "M_k2", "T_k2"})
        for reader in readers:
            reader.fit.assert_called_once()
            np.testing.assert_array_equal(reader.fit.call_args.args[0], train)
            self.assertEqual(reader.predict.call_count, 2)
            for call, width in zip(reader.predict.call_args_list, (10, 2)):
                np.testing.assert_array_equal(call.args[0], held[:, :width])

    def test_extra_depths_are_not_silently_reinterpreted(self):
        from trajuq.readout import Geometry
        with self.assertRaisesRegex(ValueError, "early, endpoint"):
            Geometry(np.zeros((2, 10, 4)), "T")

    def test_brier(self):
        self.assertAlmostEqual(float(brier(0.25, 2, 10)), (8 * .25**2 + 2 * .75**2) / 10)

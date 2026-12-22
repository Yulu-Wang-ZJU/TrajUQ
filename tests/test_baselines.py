"""Quick checks for the Table 2 adapters, independent of GPU weights."""
import unittest
import numpy as np
import pandas as pd

from trajuq.baselines.features import response_scores, NLI_METHODS
from trajuq.baselines.statistics import effective_rank_official, eigenscore_official_cache_interface
from trajuq.baselines.fit import calibrated


class BaselineTests(unittest.TestCase):
    def test_spectral(self):
        x = np.eye(10)
        self.assertAlmostEqual(effective_rank_official(x), np.log(10))
        spectrum = np.linalg.eigvalsh(np.cov(x) + 1e-3 * np.eye(10))
        self.assertAlmostEqual(eigenscore_official_cache_interface(x), np.log10(spectrum).mean())

    def test_disjoint_semantics(self):
        def group(offset):
            return [dict(branch_id=i + offset, normalized_answer=str(i // 5),
                         sequence_nll=2., mean_nll=1.) for i in range(10)]

        def relation(_, answers):
            matches = np.equal.outer(answers, answers)
            return np.eye(3)[2 * matches.astype(int)]

        row = {"feature_responses": group(0), "responses": group(10)}
        scores = response_scores(row, ["sample_consistency", *NLI_METHODS], relation, "")
        self.assertAlmostEqual(scores["sample_consistency"], .5)
        self.assertAlmostEqual(scores["semantic_entropy"], np.log(2))
        self.assertAlmostEqual(scores["sep_entropy"], np.log(2))
        self.assertAlmostEqual(scores["semantic_density"], .5)
        self.assertAlmostEqual(scores["qtn_5"], np.log(2))
        self.assertAlmostEqual(scores["qtn_5"], scores["qtn_100"])
        row["responses"] = group(0)
        with self.assertRaises(ValueError):
            response_scores(row, ["sample_consistency"], None, "")

    def test_calibration_needs_no_test_labels(self):
        inner = np.arange(50) % 5
        train = pd.DataFrame(dict(dataset="toy", question=np.arange(50),
                                  failures=np.arange(50) % 11, count=10,
                                  ln_nll=np.linspace(.1, 1, 50)))
        test = pd.DataFrame(dict(ln_nll=[.25, .75]))
        first, raw, _ = calibrated("ln_nll", train, test, inner)
        second, _, _ = calibrated("ln_nll", train, test.assign(failures=10, count=10), inner)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(raw, test.ln_nll.values)
        self.assertTrue(np.all((first >= 0) & (first <= 1)))

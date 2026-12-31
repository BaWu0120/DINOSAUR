import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ensemble import aggregate_folds


class EnsembleTests(unittest.TestCase):
    def test_cc_trims_per_pair_including_ties(self):
        scores = np.array([
            [[0, .2], [.9, .4]],
            [[.1, 1], [.1, .4]],
            [[.2, .2], [.1, .4]],
            [[.3, .5], [.5, .4]],
            [[1, .2], [.9, .4]],
        ], dtype=np.float32)
        np.testing.assert_allclose(aggregate_folds(scores, "CCO"), [[.2, .3], [.5, .4]])
        for aspect in ("BPO", "MFO"):
            np.testing.assert_array_equal(aggregate_folds(scores, aspect), scores.mean(axis=0))

    def test_cc_requires_five_folds(self):
        for count in (4, 6):
            with self.assertRaises(ValueError):
                aggregate_folds(np.zeros((count, 2, 3)), "CCO")

    def test_invalid_probability_cannot_be_trimmed_away(self):
        with self.assertRaises(ValueError):
            aggregate_folds([0., .2, .4, .6, np.nan], "CCO")

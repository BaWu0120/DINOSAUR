import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from alignment_voting import score_hits


def hits(*rows):
    return pd.DataFrame(rows, columns=["target", "bitscore", "nident", "qlen", "slen"])


class AlignmentVotingTest(unittest.TestCase):
    def test_sixth_target_votes_but_does_not_change_identity(self):
        data = hits(*[(i, 10 - i, 10, 10, 10) for i in range(5)], (5, 5, 2, 10, 10))
        scores, seqid = score_hits(data, {5: {"rare"}})
        self.assertAlmostEqual(scores["rare"], 1 / 41)
        self.assertEqual(seqid, 1.0)

    def test_best_alignment_per_target_and_full_precision(self):
        data = hits(("a", 9, 3, 3, 3), ("b", 7, 2, 5, 3), ("a", 10, 1, 3, 7))
        scores, seqid = score_hits(data, {"a": {"x", "common"}, "b": {"common"}})
        self.assertAlmostEqual(scores["x"], (10 / 7) / (10 / 7 + 14 / 5), places=12)
        self.assertAlmostEqual(scores["common"], 1)
        self.assertAlmostEqual(seqid, (10 / 3 + 14 / 3) / 17)

    def test_no_weight(self):
        for data in (hits(), hits(("a", 0, 0, 10, 10))):
            self.assertEqual(score_hits(data, {"a": {"x"}}), ({}, 0.0))


if __name__ == "__main__":
    unittest.main()

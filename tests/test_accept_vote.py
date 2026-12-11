"""Unit tests for the configurable Acceptance Gate vote fraction (min_vote_fraction).

The gate accepts an LLM-proposed index only when at least `min_vote_fraction` of the K RL heads
argmax to that same index. Lowering the fraction accepts picks that the default 0.5 rejects; the
default behaviour must stay unchanged. No torch: a small hand-built Q-matrix drives the vote.
Run from the RED_AGENT folder:  python -B -m unittest tests.test_accept_vote -v
"""
import unittest

import numpy as np

from red.llm.acceptance import AcceptanceGate


# 3 options x 5 heads. Column = head's Q over the 3 options; argmax per column = that head's pick.
# Heads 0,1 pick option 1; heads 2,3,4 pick option 0.  So option 1 gets 2/5 votes, option 0 gets 3/5.
Q = np.array([
    [1.0, 1.0, 9.0, 9.0, 9.0],   # option 0  -> picked by heads 2,3,4  (3 votes)
    [9.0, 9.0, 1.0, 1.0, 1.0],   # option 1  -> picked by heads 0,1    (2 votes)
    [0.0, 0.0, 0.0, 0.0, 0.0],   # option 2  -> never picked
])


class AcceptVoteTests(unittest.TestCase):
    def test_default_half_rejects_two_of_five(self):
        v = AcceptanceGate().accept('1', 3, Q)                 # 2/5 < 0.5*5=2.5 -> reject
        self.assertFalse(v['accepted'])
        self.assertEqual((v['votes'], v['k']), (2, 5))
        self.assertTrue(v['reason'].startswith('vote'))

    def test_lower_fraction_accepts_two_of_five(self):
        v = AcceptanceGate(min_vote_fraction=0.4).accept('1', 3, Q)   # 2 >= 0.4*5=2.0 -> accept
        self.assertTrue(v['accepted'])
        self.assertEqual(v['index'], 1)

    def test_very_low_fraction_accepts_single_vote(self):
        v = AcceptanceGate(min_vote_fraction=0.2).accept('1', 3, Q)   # 2 >= 0.2*5=1.0 -> accept
        self.assertTrue(v['accepted'])

    def test_majority_pick_accepted_at_default(self):
        v = AcceptanceGate().accept('0', 3, Q)                 # 3/5 >= 2.5 -> accept (default unchanged)
        self.assertTrue(v['accepted'])
        self.assertEqual(v['votes'], 3)

    def test_out_of_range_still_rejected_regardless_of_fraction(self):
        v = AcceptanceGate(min_vote_fraction=0.0).accept('9', 3, Q)   # index 9 not in [0,3)
        self.assertFalse(v['accepted'])
        self.assertEqual(v['reason'], 'out_of_range')


if __name__ == '__main__':
    unittest.main()

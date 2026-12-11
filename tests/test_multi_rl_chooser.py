"""Unit tests for MultiRlChooser (multi-RL layer in the Caldera path).

No torch: fake agents whose q_matrix returns a fixed [n_eligible, K] array (a tiny object that mimics the
torch .detach().cpu().numpy() chain). Verifies max-Q routing picks the most-confident specialist and that the
Acceptance Gate vote uses that routed specialist's heads.
Run from the RED_AGENT folder:  python -B -m unittest tests.test_multi_rl_chooser -v
"""
import unittest

import numpy as np

from red.caldera.choosers import MultiRlChooser


class _FakeT:
    def __init__(self, a): self._a = a
    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return self._a


class _FakeCfg:
    def __init__(self, main_head): self.main_head = main_head


class _FakeAgent:
    """q_matrix ignores the features and returns a fixed [n, K] matrix (n must match the eligible count)."""
    def __init__(self, qm, main_head=0):
        self._qm = np.asarray(qm, dtype=np.float64)
        self.cfg = _FakeCfg(main_head)
    def q_matrix(self, feats):
        return _FakeT(self._qm)


class _Link:
    def __init__(self, tactic): self.tactic = tactic


# Two mapped candidates (discovery, privilege-escalation) + one unmapped (excluded from eligible).
LINKS = [_Link('discovery'), _Link('privilege-escalation'), _Link('not-a-real-tactic')]

# general is least confident (max main-head Q = 1); advance is most confident (max = 5) -> routed to advance.
GENERAL = _FakeAgent([[1.0, 0.0], [0.0, 0.0]])
ADVANCE = _FakeAgent([[5.0, 0.0], [0.0, 0.0]])   # both heads argmax row 0 -> position 0


class MultiRlChooserTests(unittest.TestCase):
    def setUp(self):
        self.chooser = MultiRlChooser({'general': GENERAL, 'advance': ADVANCE}, theta=0.0, delta=1.0)

    def test_routes_to_most_confident_specialist(self):
        idx, info = self.chooser.choose(LINKS, tick=1, horizon=10)
        self.assertEqual(info['stage'], 'advance')     # 5 > 1
        self.assertIn(idx, (0, 1))                     # an eligible original index

    def test_vote_accepts_action_both_heads_rank_first(self):
        v = self.chooser.vote(LINKS, index=0, tick=1, horizon=10)   # position 0: both heads pick it
        self.assertTrue(v['accepted'])
        self.assertEqual((v['votes'], v['heads']), (2, 2))
        self.assertEqual(v['stage'], 'advance')

    def test_vote_rejects_action_no_head_ranks_first(self):
        v = self.chooser.vote(LINKS, index=1, tick=1, horizon=10)   # position 1: no head picks it
        self.assertFalse(v['accepted'])
        self.assertEqual(v['votes'], 0)

    def test_vote_unmapped_index_refused(self):
        v = self.chooser.vote(LINKS, index=2, tick=1, horizon=10)   # the unmapped link
        self.assertFalse(v['accepted'])
        self.assertFalse(v['mapped'])

    def test_no_mapped_candidate(self):
        idx, info = self.chooser.choose([_Link('not-a-real-tactic')], tick=1, horizon=10)
        self.assertIsNone(idx)
        self.assertEqual(info['source'], 'rl_no_mapped_candidate')

    def test_tactic_level_vote_accepts_same_tactic_different_index(self):
        # Two candidates of the SAME tactic (both 'discovery' -> 'collection'). Heads argmax position 0, but the
        # LLM picked position 1. Old per-index vote would reject (0 votes); tactic-level vote accepts, because
        # both positions share the tactic the heads ranked first.
        links = [_Link('discovery'), _Link('discovery')]
        agent = _FakeAgent([[9.0, 9.0], [0.0, 0.0]])   # both heads argmax row 0
        chooser = MultiRlChooser({'general': agent}, theta=0.0, delta=1.0)
        v = chooser.vote(links, index=1, tick=1, horizon=10)   # position 1, same tactic as position 0
        self.assertTrue(v['accepted'])
        self.assertEqual((v['votes'], v['heads']), (2, 2))


if __name__ == '__main__':
    unittest.main()

"""Unit tests for select_accepted_batch (multi-attack-per-step on one beacon).

The agent, in RL+LLM mode, screens several LLM candidates through the Acceptance Gate and sends EVERY accepted one
together on the single beacon (up to BATCH_MAX). This tests that pure selection logic — no torch, no Caldera.
Run from the RED_AGENT folder:  python -B -m unittest tests.test_batch_select -v
"""
import types
import sys
import unittest

# select_accepted_batch lives in agent_loop, which imports torch-pulling siblings; stub them so the import stays pure.
for _name in ('red.caldera.experience', 'red.agents.rl'):
    if _name not in sys.modules:
        sys.modules[_name] = types.ModuleType(_name)
sys.modules['red.caldera.experience'].CalderaExperienceRecorder = object
sys.modules['red.agents.rl'].MultiHeadDDQNAgent = object

from red.caldera.agent_loop import select_accepted_batch, _mapped_verdict


class _Link:
    def __init__(self, tactic): self.tactic = tactic


class MappedVerdictTests(unittest.TestCase):
    def test_mapped_tactic_accepted(self):
        v = _mapped_verdict(_Link('privilege-escalation'))
        self.assertTrue(v['accepted'])
        self.assertEqual(v['reason'], 'mapped')

    def test_unmapped_tactic_rejected(self):
        v = _mapped_verdict(_Link('not-a-real-tactic'))
        self.assertFalse(v['accepted'])
        self.assertEqual(v['reason'], 'unmapped')

    def test_missing_tactic_rejected(self):
        v = _mapped_verdict(_Link(None))
        self.assertFalse(v['accepted'])


def _vote(accepted_set):
    """Return a vote_fn that accepts an index iff it is in accepted_set."""
    return lambda c: {'accepted': c in accepted_set, 'votes': 3 if c in accepted_set else 0, 'heads': 5, 'stage': 'advance'}


class BatchSelectTests(unittest.TestCase):
    def test_keeps_every_accepted_up_to_cap(self):
        batch, tried = select_accepted_batch([0, 1, 2, 3], _vote({0, 1, 2, 3}), cap=3)
        self.assertEqual(batch, [0, 1, 2])          # capped at 3
        self.assertEqual(len(tried), 4)             # all four were screened/logged

    def test_only_accepted_candidates_are_batched(self):
        batch, tried = select_accepted_batch([0, 1, 2, 3], _vote({1, 3}), cap=3)
        self.assertEqual(batch, [1, 3])
        self.assertEqual([t['accepted'] for t in tried], [False, True, False, True])

    def test_none_accepted_gives_empty_batch(self):
        batch, tried = select_accepted_batch([0, 1, 2], _vote(set()), cap=3)
        self.assertEqual(batch, [])
        self.assertEqual(len(tried), 3)

    def test_cap_of_one_is_single_action(self):
        batch, _ = select_accepted_batch([5, 6, 7], _vote({5, 6, 7}), cap=1)
        self.assertEqual(batch, [5])


if __name__ == '__main__':
    unittest.main()

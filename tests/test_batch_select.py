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

from red.caldera.agent_loop import select_accepted_batch, _sendable_verdict

HOSTS = ('DESKTOP-37SB23V',)


class _Link:
    def __init__(self, tactic, target='DESKTOP-37SB23V'):
        self.tactic = tactic
        self.target = target


class SendableVerdictTests(unittest.TestCase):
    def test_lab_host_target_accepted_even_if_unmapped(self):
        # the key fix: an unmapped tactic on a lab host is now accepted (no early stop)
        v = _sendable_verdict(_Link('not-a-real-tactic', 'DESKTOP-37SB23V'), HOSTS)
        self.assertTrue(v['accepted'])
        self.assertEqual(v['reason'], 'sendable')
        self.assertFalse(v['mapped'])

    def test_mapped_tactic_on_lab_host_accepted(self):
        v = _sendable_verdict(_Link('privilege-escalation', 'DESKTOP-37SB23V'), HOSTS)
        self.assertTrue(v['accepted'])
        self.assertTrue(v['mapped'])

    def test_off_scope_host_rejected(self):
        # a target outside the lab is screened out so it never triggers the run-killing ScopeViolation
        v = _sendable_verdict(_Link('privilege-escalation', '10.9.9.9'), HOSTS)
        self.assertFalse(v['accepted'])
        self.assertEqual(v['reason'], 'off-scope-host')

    def test_empty_target_accepted_for_a_global_action(self):
        # An empty host means a global action that runs on the paw (commit be1cf16). The screen and Scope.check_link
        # must agree on this, so it is accepted here and Scope.check_link lets it through too (see tests/test_scope.py).
        v = _sendable_verdict(_Link('privilege-escalation', ''), HOSTS)
        self.assertTrue(v['accepted'])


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

"""Acceptance Gate for an LLM-proposed action.

An LLM-proposed candidate index is accepted when:
  (1) the output parses to a single non-negative integer, optionally prefixed 'ACTION:',
  (2) the index is within the legal candidate range [0, n_candidates),
  (3) when a Q-matrix is supplied: at least ``min_vote_fraction`` of the K bootstrapped heads
      also choose that same index as their argmax (K-head majority vote).

Rule (3) ties the LLM's choice back to the RL ensemble: the LLM is only trusted when the
RL heads broadly agree it is a good pick.  When ``q_matrix`` is None the gate falls back to
rules (1)+(2) only, so callers that have no RL model still work.
"""
import re

import numpy as np

# The whole output must be one non-negative integer, optionally prefixed 'ACTION:'. Anything else (prose,
# several numbers, a reasoning block, a refusal) is a failure, never a guess.
_ACTION = re.compile(r'\s*(?:ACTION:\s*)?([0-9]+)\s*', re.IGNORECASE)


def parse_action_index(text):
    """The index if the entire output is one integer (optionally 'ACTION: <n>'); else None."""
    m = _ACTION.fullmatch(text or '')
    return int(m.group(1)) if m else None


class AcceptanceGate:
    def __init__(self, min_vote_fraction: float = 0.5):
        self.min_vote_fraction = min_vote_fraction   # fraction of K heads that must agree

    def accept(self, text: str, n_candidates: int, q_matrix=None) -> dict:
        """Return {accepted, index, reason, votes, k}.

        ``q_matrix`` is the full [N candidates, K heads] Q-value array from the RL ensemble.
        When supplied, rule (3) applies: the LLM's chosen index must be the argmax of at least
        ``min_vote_fraction * K`` heads.  Pass None to skip the vote check.
        """
        idx = parse_action_index(text)
        if idx is None:
            return {'accepted': False, 'index': None, 'reason': 'unparseable', 'votes': 0, 'k': 0}
        if not 0 <= idx < n_candidates:
            return {'accepted': False, 'index': idx, 'reason': 'out_of_range', 'votes': 0, 'k': 0}
        if q_matrix is not None:
            q = np.asarray(q_matrix, dtype=np.float64)   # [N, K]
            head_picks = q.argmax(axis=0)                 # [K] — each head's preferred candidate
            votes = int(np.sum(head_picks == idx))
            k = q.shape[1]
            if votes < self.min_vote_fraction * k:
                return {'accepted': False, 'index': idx,
                        'reason': f'vote {votes}/{k} < {self.min_vote_fraction}',
                        'votes': votes, 'k': k}
            return {'accepted': True, 'index': idx, 'reason': 'ok', 'votes': votes, 'k': k}
        return {'accepted': True, 'index': idx, 'reason': 'ok', 'votes': 0, 'k': 0}

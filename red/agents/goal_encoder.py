"""Goal-conditioned RL feature extension (Thesis contribution — Chapter 4).

Appends a 5-dim one-hot goal vector to the base 20-dim CAGE-4 feature,
creating a 25-dim feature for goal-conditioned DDQN.  The goal encodes
the current MITRE ATT&CK kill-chain stage so the RL network can learn
*stage-specific* value functions within one model.

  base feature  (20 dims)  — tactic one-hot + 12 context values (unchanged)
  goal vector   ( 5 dims)  — one-hot for {recon, foothold, lateral, persist, impact}
  ─────────────────────────
  full feature  (25 dims)  = np.concatenate([base, goal])

Usage — training:
    encoder = GoalEncoder()
    full    = encoder.augment(candidate_feature_vector, state)

Usage — batch (all candidates at one step):
    full_list = encoder.augment_batch([c[2] for c in candidates], state)

The base 20-dim system still works unchanged; only GoalConditionedDDQN uses 25-dim.
Create a GoalConditionedDDQN with ``input_dim=GoalEncoder.TOTAL_DIM`` and use
augment_batch before each act() / add() call.
"""
from __future__ import annotations
import numpy as np
from red.simulator.cage4 import DIM as _BASE_DIM

GOAL_DIM   = 5
TOTAL_DIM  = _BASE_DIM + GOAL_DIM   # 25

# Stage-index mapping (order = kill-chain progression)
_IDX = {
    'recon':    0,
    'foothold': 1,
    'lateral':  2,
    'persist':  3,
    'impact':   4,
}


class GoalEncoder:
    """Encodes current kill-chain stage as a one-hot appended to the base feature.

    Stateless — one instance may be shared across choosers, trainers, and evaluators.
    """

    GOAL_DIM  = GOAL_DIM
    TOTAL_DIM = TOTAL_DIM

    def stage_key(self, state: dict) -> str:
        """Return the stage string for the current snapshot state dict."""
        if not state.get('restricted') and not state.get('foothold'):
            return 'recon'
        if not state.get('foothold'):
            return 'foothold'
        if state.get('privilege'):
            return 'impact'
        if state.get('session_count', 0) < 3:
            return 'lateral'
        return 'persist'

    def encode(self, state: dict) -> np.ndarray:
        """Return a (GOAL_DIM,) float32 one-hot for the current stage."""
        vec = np.zeros(GOAL_DIM, dtype=np.float32)
        vec[_IDX[self.stage_key(state)]] = 1.0
        return vec

    def augment(self, feature: np.ndarray, state: dict) -> np.ndarray:
        """Append goal one-hot to a single (BASE_DIM,) feature → (TOTAL_DIM,)."""
        return np.concatenate([feature, self.encode(state)])

    def augment_batch(self, features: list[np.ndarray], state: dict) -> list[np.ndarray]:
        """Augment a list of (BASE_DIM,) feature vectors with the same goal one-hot."""
        goal = self.encode(state)
        return [np.concatenate([f, goal]) for f in features]

    def strip_goal(self, feature: np.ndarray) -> np.ndarray:
        """Remove the goal suffix — returns the base (BASE_DIM,) feature."""
        return feature[:_BASE_DIM]

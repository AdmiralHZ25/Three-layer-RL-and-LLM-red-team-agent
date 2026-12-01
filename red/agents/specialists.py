"""Specialist ensemble: three MultiHeadDDQNAgent instances, one per attack stage.

Each specialist is trained only on transitions that belong to its stage.
``filter_candidates`` uses the tactic one-hot (vector[0:8]) to restrict
the candidate set to the tactics that are legal for the given stage.
"""
import random

import numpy as np

from red.caldera.mapping import TACTIC_NAMES
from red.agents.rl import MultiHeadDDQNAgent
from red.agents.settings import MultiHeadConfig
from red.agents.stage_router import StageRouter

_N_STAGES = 3


class SpecialistEnsemble:
    def __init__(self, cfgs: list[MultiHeadConfig] | None = None):
        if cfgs is None:
            cfgs = [MultiHeadConfig(seed=42 + i) for i in range(_N_STAGES)]
        if len(cfgs) != _N_STAGES:
            raise ValueError(f'Need exactly {_N_STAGES} configs, got {len(cfgs)}')
        self.rl: list[MultiHeadDDQNAgent] = [MultiHeadDDQNAgent(c) for c in cfgs]
        self._router = StageRouter()

    # ------------------------------------------------------------------

    def filter_candidates(self, candidates: list, stage: int) -> list:
        """Return the subset of *candidates* whose tactic is allowed in *stage*.

        Each element of *candidates* is (agent, action, vector, target).
        vector[0:len(TACTIC_NAMES)] is the tactic one-hot.
        """
        allowed = self._router.tactic_mask(stage)
        n_tactic = len(TACTIC_NAMES)
        filtered = []
        for c in candidates:
            vec = c[2]
            tactic_idx = int(np.asarray(vec[:n_tactic]).argmax())
            if TACTIC_NAMES[tactic_idx] in allowed:
                filtered.append(c)
        return filtered

    def act(self, candidates: list, stage: int, epsilon: float, rng):
        """Choose one candidate from the stage-filtered set via rl[stage].

        Returns (chosen_candidate, filtered_index) or (None, None) when no
        valid candidate exists for the stage.
        """
        filtered = self.filter_candidates(candidates, stage)
        if not filtered:
            return None, None
        features = [c[2] for c in filtered]
        idx = self.rl[stage].act(features, epsilon=epsilon, rng=rng)
        if idx is None:
            return None, None
        return filtered[idx], idx

    def add_transition(self, stage: int, feature, reward: float,
                       next_features: list, done: bool, ticks: int) -> None:
        """Store one transition in the replay buffer of rl[stage]."""
        self.rl[stage].add(feature, reward, next_features, done, ticks)


class TransitionRouter:
    """Bridges episode.py's transition_router interface to SpecialistEnsemble."""

    def __init__(self, ensemble: SpecialistEnsemble, goal_encoder=None):
        self.ensemble = ensemble
        self._router = StageRouter()
        self._state: dict = {}
        self._goal_enc = goal_encoder  # GoalEncoder or None

    def update_state(self, state: dict) -> None:
        """Call each step with the result of snapshot(env)."""
        self._state = state

    def add(self, choice, feature, reward: float, next_candidates: list, used: int) -> None:
        stage = self._router.route(self._state)
        if self._goal_enc is not None:
            feature = self._goal_enc.augment(feature, self._state)
            next_features = self._goal_enc.augment_batch([c[2] for c in next_candidates], self._state)
        else:
            next_features = [c[2] for c in next_candidates]
        done = not next_candidates
        self.ensemble.add_transition(stage, feature, reward, next_features, done, used)


class HierarchicalChooser:
    """Chooser for episode.py: select action from SpecialistEnsemble based on current stage."""

    def __init__(self, ensemble: SpecialistEnsemble, epsilon: float = 0.3, seed: int = 0,
                 goal_encoder=None):
        self.ensemble = ensemble
        self._router = StageRouter()
        self._state: dict = {}
        self._rng = random.Random(seed)
        self.epsilon = epsilon
        self._goal_enc = goal_encoder  # GoalEncoder or None

    def update_state(self, state: dict) -> None:
        self._state = state

    def choose(self, candidates: list, knowledge, ticks: int):
        from red.simulator.chooser import Choice
        stage = self._router.route(self._state)

        # Augment candidate features with goal one-hot if goal encoding is enabled
        if self._goal_enc is not None and candidates:
            augmented = self._goal_enc.augment_batch([c[2] for c in candidates], self._state)
            candidates = [(c[0], c[1], aug, c[3]) for c, aug in zip(candidates, augmented)]

        chosen, _ = self.ensemble.act(candidates, stage, self.epsilon, self._rng)
        if chosen is None:
            idx = self._rng.randrange(len(candidates))
            return Choice(index=idx, source='hierarchical_fallback', meta={'stage': stage})
        orig_idx = candidates.index(chosen)
        return Choice(index=orig_idx, source=f'specialist_{stage}', meta={'stage': stage})

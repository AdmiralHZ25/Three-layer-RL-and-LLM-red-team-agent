"""GoalAwareStagedChooser — ties milestone routing, observation analyst, and goal encoding together.

Wraps any chooser (StagedHybridChooser or simpler) with:
  1. ``update_state(state_dict)`` — episode.py already calls this on any chooser that has it,
     so this wrapper plugs into the existing episode loop without changes.
  2. Milestone-based stage routing — ``state_ref['state']`` is passed to the stage_provider
     (e.g. make_milestone_provider) so the correct specialist is selected every step.
  3. Dynamic ``prompt_goal`` — after update_state the ObservationAnalyst rewrites the LLM
     mission statement to match the current phase and observation counts.
  4. Optional GoalEncoder — if provided, candidate feature vectors are augmented with the
     5-dim goal one-hot before they reach the inner chooser's RL network.

Typical wiring for a training run:

    state_ref  = {'state': {}}
    provider   = make_milestone_provider(state_ref)        # 3-stage or 5-stage
    specialists = StageSpecialists({'recon': rl_recon, 'advance': rl_advance,
                                    'impact': rl_impact, 'general': rl_general})
    inner      = StagedHybridChooser(specialists, provider, theta=0.5, delta=0.1,
                                     llm_local=None)
    wrapped    = GoalAwareStagedChooser(inner, state_ref)
    # pass wrapped as chooser= to episode()
"""
from __future__ import annotations
from typing import Any

from red.agents.obs_analyst import ObservationAnalyst
from red.agents.goal_encoder import GoalEncoder


class GoalAwareStagedChooser:
    """Chooser wrapper that keeps stage routing and LLM goal in sync with episode state.

    Compatible with episode.py's chooser interface:
        choose(candidates, knowledge, tick) -> Choice
        update_state(state_dict)            -> None   [optional hook, already there]
    """

    def __init__(
        self,
        inner,
        state_ref: dict,
        analyst: ObservationAnalyst | None = None,
        goal_encoder: GoalEncoder | None = None,
    ):
        """
        inner        : inner chooser (StagedHybridChooser or any choose()-compatible object).
        state_ref    : mutable dict with key 'state' holding the current snapshot; must be
                       the same dict used by the stage_provider passed to the inner chooser.
        analyst      : ObservationAnalyst (created automatically if None).
        goal_encoder : GoalEncoder for 25-dim features (None = keep base 20-dim features).
        """
        self._inner = inner
        self._state_ref = state_ref
        self._analyst = analyst or ObservationAnalyst()
        self._goal_enc = goal_encoder
        self._knowledge: Any = None

    # ──────────────────────────────────────────────────────────────
    # episode.py hooks
    # ──────────────────────────────────────────────────────────────

    def update_state(self, state: dict) -> None:
        """Called by episode.py every step. Updates routing state and LLM goal."""
        self._state_ref['state'] = state

        # Refresh the LLM mission statement if the inner chooser supports it
        if self._knowledge is not None and hasattr(self._inner, 'prompt_goal'):
            self._inner.prompt_goal = self._analyst.analyze(self._knowledge, state)

    # ──────────────────────────────────────────────────────────────
    # Chooser interface
    # ──────────────────────────────────────────────────────────────

    def choose(self, candidates, knowledge=None, tick=None):
        self._knowledge = knowledge  # cache for the next update_state call

        if self._goal_enc is not None and candidates:
            state = self._state_ref.get('state', {})
            # Replace feature vectors (index 2 of each candidate tuple) with goal-augmented ones
            augmented = self._goal_enc.augment_batch([c[2] for c in candidates], state)
            candidates = [
                (c[0], c[1], aug, c[3])
                for c, aug in zip(candidates, augmented)
            ]

        return self._inner.choose(candidates, knowledge, tick)

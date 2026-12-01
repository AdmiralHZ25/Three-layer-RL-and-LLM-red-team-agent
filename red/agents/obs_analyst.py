"""Observation Analyst: turns Knowledge + episode state into a natural-language attack objective.

The objective string becomes the LLM's ``prompt_goal`` inside StagedHybridChooser so
the language model understands *what* the red team is currently trying to do (direction
and objective), not just the list of legal candidates.

Design:
  * No LLM calls here — purely rule-based so it adds zero latency.
  * Called once per step (after update_state) by GoalAwareStagedChooser.
  * Enriches the base template with live observation counts for context.

The analyst is stateless; create one instance and reuse it across episodes.
"""
from __future__ import annotations


class ObservationAnalyst:
    """Stateless analyst: analyze(knowledge, state) → goal text string."""

    # Base objective templates per stage key
    _TEMPLATES: dict[str, str] = {
        'recon': (
            'Mission: reconnaissance. Discover all hosts in the restricted and operational zones. '
            'Use DiscoverRemoteSystems and StealthServiceDiscovery. '
            'Build a complete map before attempting exploitation.'
        ),
        'foothold': (
            'Mission: gain initial access. You have reached the restricted zone. '
            'Use ExploitRemoteService on restricted-zone hosts to establish a session in the operational zone. '
            'Avoid Sleep unless no exploit target is available.'
        ),
        'advance': (
            'Mission: lateral movement and credential access. '
            'Use ExploitRemoteService to pivot deeper into the operational zone. '
            'Then use PrivilegeEscalate to gain admin access. '
            'Focus on hosts you have not yet exploited.'
        ),
        'lateral': (
            'Mission: lateral movement. Pivot through the operational zone using ExploitRemoteService. '
            'Establish sessions on multiple hosts to maximise your foothold. '
            'Credential access enables deeper pivot — try hosts not yet reached.'
        ),
        'persist': (
            'Mission: persistence and stealth. Maintain and secure existing sessions. '
            'Use DiscoverDeception to identify blue-team traps. '
            'Establish new sessions on hosts you have not yet reached before impacting.'
        ),
        'impact': (
            'Mission: operational impact. You have privileged access. '
            'Use Impact or DegradeServices on operational-zone hosts to complete the objective. '
            'Go directly for Impact — do not delay.'
        ),
        'general': (
            'Mission: advance through the kill chain. '
            'Discover hosts, exploit services, escalate privileges, then cause Impact. '
            'Prefer actions that make measurable progress; avoid Sleep.'
        ),
    }

    def analyze(self, knowledge, state: dict) -> str:
        """Return a goal text string based on the current stage and observation counts.

        ``knowledge``: a red.simulator.cage4.Knowledge instance (or duck-typed).
        ``state``:     the snapshot dict from red.simulator.cage4.snapshot().
        """
        stage = self._stage_key(state)
        base = self._TEMPLATES.get(stage, self._TEMPLATES['general'])

        # Enrich with live observation counts
        n_known = len(getattr(knowledge, 'known', set())) if knowledge else 0
        all_sessions = set()
        for s in getattr(knowledge, 'current_sessions', {}).values():
            all_sessions.update(s)
        n_sessions = len(all_sessions)

        if n_known > 0:
            detail = f' [{n_known} hosts known, {n_sessions} active sessions]'
            return base.rstrip('.') + detail + '.'
        return base

    @staticmethod
    def _stage_key(state: dict) -> str:
        if not state.get('restricted') and not state.get('foothold'):
            return 'recon'
        if not state.get('foothold'):
            return 'foothold'
        if state.get('privilege'):
            return 'impact'
        if state.get('session_count', 0) < 3:
            return 'lateral'
        return 'persist'

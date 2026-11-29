"""Dynamic Action Space registry for Caldera emulation runs.

The registry is a persistent pool of PotentialLink objects fetched from the Caldera server.
It tracks per-ability success scores and failure counts so the shortlist stays relevant and
fast: abilities that consistently fail are deprioritized, abilities that produce useful output
rise to the top.

Diagram role (Figure 6, step 9): after the LLM or RL picks an action and it succeeds,
``record_success`` is called so that action's score rises and it surfaces earlier in future
shortlists.  ``update_pool`` is called each step with the latest server candidates so new
abilities (added to Caldera mid-run) are discovered automatically.
"""
from __future__ import annotations

from typing import Iterable, Optional

from red.caldera.models import PotentialLink


class DynamicActionRegistry:
    """Persistent pool of Caldera abilities that grows and shrinks with the environment.

    Usage per run:
        registry = DynamicActionRegistry()
        registry.reset_run()
        for step in run:
            registry.update_pool(client.get_candidates(...))
            links = registry.available(stage_tactics=['execution', 'lateral-movement'])
            # ... choose and execute ...
            registry.mark_sent(chosen.ability_id)
            registry.record_success(chosen.ability_id)   # or record_failure
    """

    def __init__(self, deprioritize_threshold: int = 5):
        self._deprioritize_threshold = deprioritize_threshold
        self._pool: dict[str, PotentialLink] = {}       # ability_id -> link
        self._scores: dict[str, float] = {}             # ability_id -> cumulative success score
        self._failures: dict[str, int] = {}             # ability_id -> consecutive failure count
        self._tried: set[str] = set()                   # sent in the current run

    # ── pool management ─────────────────────────────────────────────────────────

    def update_pool(self, links: Iterable[PotentialLink]) -> None:
        """Merge server candidates into the pool.

        New abilities are added with score 0.  Existing scores and failure counts are kept so
        history survives across steps.
        """
        for link in links:
            aid = link.ability_id
            self._pool[aid] = link          # always refresh the link object (command may change)
            self._scores.setdefault(aid, 0.0)
            self._failures.setdefault(aid, 0)

    def remove(self, ability_id: str) -> None:
        """Remove an ability from the pool entirely (e.g. server withdrew it)."""
        self._pool.pop(ability_id, None)
        self._scores.pop(ability_id, None)
        self._failures.pop(ability_id, None)
        self._tried.discard(ability_id)

    # ── run-level state ──────────────────────────────────────────────────────────

    def reset_run(self) -> None:
        """Call at the start of each Caldera operation: clears the tried set so all pool
        abilities become available again (scores and failure counts are kept)."""
        self._tried.clear()

    def mark_sent(self, ability_id: str) -> None:
        """Record that this ability was sent in the current run.

        It will be excluded from ``available()`` for the rest of this run.
        """
        self._tried.add(ability_id)

    # ── feedback ─────────────────────────────────────────────────────────────────

    def record_success(self, ability_id: str, reward: float = 1.0) -> None:
        """LLM or RL action produced useful output.

        Increments the success score and resets the consecutive failure count.
        """
        self._scores[ability_id] = self._scores.get(ability_id, 0.0) + reward
        self._failures[ability_id] = 0

    def record_failure(self, ability_id: str) -> None:
        """Action failed (non-zero Caldera link status or Acceptance Gate rejection).

        Increments the consecutive failure count.  When the count reaches
        ``deprioritize_threshold`` the ability is excluded from ``available()``.
        """
        self._failures[ability_id] = self._failures.get(ability_id, 0) + 1

    # ── query ────────────────────────────────────────────────────────────────────

    def available(
        self,
        stage_tactics: Optional[list[str]] = None,
        exclude_tried: bool = True,
        deprioritize_threshold: Optional[int] = None,
    ) -> list[PotentialLink]:
        """Return active candidates as a list sorted by success score (descending).

        Args:
            stage_tactics: when given, only abilities whose ``tactic`` is in this list are
                included.  Pass None to include all tactics.
            exclude_tried: exclude abilities already sent in this run (default True).
            deprioritize_threshold: abilities with failure_count >= this value are excluded.
                Defaults to the value set at construction time.
        """
        threshold = deprioritize_threshold if deprioritize_threshold is not None \
            else self._deprioritize_threshold
        result = []
        for aid, link in self._pool.items():
            if exclude_tried and aid in self._tried:
                continue
            if self._failures.get(aid, 0) >= threshold:
                continue
            if stage_tactics is not None and link.tactic not in stage_tactics:
                continue
            result.append(link)
        result.sort(key=lambda lnk: -self._scores.get(lnk.ability_id, 0.0))
        return result

    # ── introspection ────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._pool)

    def stats(self) -> dict:
        """Summary counts for logging."""
        threshold = self._deprioritize_threshold
        deprioritized = sum(1 for c in self._failures.values() if c >= threshold)
        return {
            'pool_size': len(self._pool),
            'tried': len(self._tried),
            'deprioritized': deprioritized,
            'available': len(self._pool) - len(self._tried) - deprioritized,
        }

    def top_abilities(self, n: int = 10) -> list[tuple[str, float]]:
        """The n highest-scored ability ids and their scores, for debugging."""
        ranked = sorted(self._scores.items(), key=lambda kv: -kv[1])
        return ranked[:n]

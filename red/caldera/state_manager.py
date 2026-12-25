"""Observation & Shared State Manager (Single Source of Truth) for Stage-Pipelined RED_AGENT.

Bridges raw target observations from the real Windows Victim VM (returned through Caldera/Sandcat)
into TWO consistent views:
  1. Numeric RL state-action vectors (20-dim, all context slots populated — no zero-filled blind RL)
     plus structured MDP rewards and off-policy Bootstrapped DQN replay transitions.
  2. Structured facts, error logs, and per-step failure masks for the Planner, Local LLM, and API LLM.

Every mutation is protected by a lock so concurrent Stage 1 / Stage 2 / Stage 3 workers share
observations safely without duplicating work or repeating failed actions.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from red.caldera.ability_memory import AbilityMemory, family_key, is_timeout_status, outcome_ok
from red.caldera.audit import risk_tier
from red.caldera.facts import extract_facts
from red.caldera.features import CALDERA_FEATURE_DIM, caldera_features
from red.caldera.mapping import tactic_class
from red.caldera.mcp_server import SharedMemoryHub
from red.caldera.mission import MilestoneTracker, has_av_block
from red.caldera.planner import DATA_LABEL, notes_text, objective_terms, relevance_score
from red.caldera.stage_router import category_of

# MDP reward weights aligned with the approved Bootstrapped DQN workflow
STEP_COST = -0.05
EXEC_FAIL_PENALTY = -1.0
NEW_FACT_BONUS = 0.5
STEP_SUCCESS_BONUS = 5.0
STAGE_HANDOFF_BONUS = 10.0
OBJECTIVE_PROVEN_BONUS = 100.0

STAGE_TO_NORM = {
    'stage1': 0.0, 'recon': 0.0,
    'stage2': 0.5, 'advance': 0.5,
    'stage3': 1.0, 'impact': 1.0,
}
STAGE_TO_CATEGORY = {
    'stage1': 'recon', 'recon': 'recon',
    'stage2': 'advance', 'advance': 'advance',
    'stage3': 'impact', 'impact': 'impact',
}

_ACCESS_DENIED_MARKERS = ('access is denied', 'requires elevation', 'permission denied', 'unauthorizedaccess')
_ATOMIC_MISSING = 'PathToAtomicsFolder'


@dataclass(frozen=True)
class ObservationVerdict:
    """Evaluated outcome of executing one action on the Windows Victim VM."""
    exec_ok: bool                 # True when command ran cleanly (status 0, non-empty, no failure markers)
    step_succeeded: bool          # True when exec_ok AND step post-conditions (if any) are satisfied
    new_facts: Tuple[Tuple[str, str], ...]
    reward: float
    reason: str
    av_blocked: bool = False
    access_denied: bool = False
    timed_out: bool = False
    error_excerpt: str = ''


@dataclass
class ErrorRecord:
    path_id: str
    stage: str
    step_id: str
    source: str
    ability_id: str
    ability_name: str
    status: str
    reason: str
    excerpt: str


def _clean_excerpt(raw: str, max_chars: int = 220) -> str:
    text = ' '.join((raw or '').replace('\r', ' ').replace('\n', ' ').split())
    text = ''.join(ch for ch in text if 32 <= ord(ch) < 127)
    return text[:max_chars]


class EnvironmentStateManager:
    """Thread-safe Single Source of Truth for live Windows Victim observations, RL state, and replay."""

    def __init__(
        self,
        lab_hosts: Sequence[str],
        initial_privilege: Optional[str] = None,
        hub: Optional[SharedMemoryHub] = None,
        ability_memory: Optional[AbilityMemory] = None,
        experience_recorder=None,
    ):
        self.own_hosts: Set[str] = {h.lower() for h in lab_hosts if h}
        self.hub: SharedMemoryHub = hub if hub is not None else SharedMemoryHub()
        self.ability_memory: AbilityMemory = ability_memory if ability_memory is not None else AbilityMemory()
        self.experience_recorder = experience_recorder
        self.milestones = MilestoneTracker()

        self._lock = threading.Lock()
        self.foothold: bool = False
        self.elevated: bool = (str(initial_privilege or '').strip().lower() == 'elevated')
        self.advance_done: bool = False
        self.av_blocked: bool = False
        self.access_denied_seen: bool = False
        self.timeout_seen: bool = False
        self.blocked_families: Set[str] = set()
        self.atomic_missing: bool = False

        self.facts: Set[Tuple[str, str]] = set()
        self.error_log: List[ErrorRecord] = []
        self.history_lines: List[str] = []
        self.accumulated_outputs: List[str] = []
        # Per-path isolated outputs so each worker verifies only its own evidence
        self._path_outputs: Dict[str, List[str]] = {}

        # Per-ability outcome stats for real RL feature slot 18
        self._ability_stats: Dict[str, Tuple[int, int]] = {}  # ability_id -> (ok_count, fail_count)
        # Actions already tried (failed or succeeded) per (path_id, step_id) so recovery never loops on same action
        self._tried_in_step: Dict[Tuple[str, str], Set[str]] = {}
        # Global sent ability_ids per path so a path does not repeat identical abilities blindly
        self._sent_in_path: Dict[str, Set[str]] = {}

        # Pull any facts already present in hub
        for item in self.hub.read_all():
            self.facts.add((item['kind'], item['value']))

    # ------------------------------------------------------------------
    # State Queries (thread-safe snapshots)
    # ------------------------------------------------------------------

    def snapshot(self) -> dict:
        with self._lock:
            return {
                'foothold': self.foothold,
                'elevated': self.elevated,
                'advance_done': self.advance_done,
                'av_blocked': self.av_blocked,
                'access_denied_seen': self.access_denied_seen,
                'timeout_seen': self.timeout_seen,
                'facts_count': len(self.facts),
                'facts': sorted(self.facts),
                'error_count': len(self.error_log),
                'milestones': self.milestones.summary(),
            }

    def path_evidence_text(self, path_id: str) -> str:
        """Return raw target outputs collected specifically by ``path_id`` (isolated from sibling workers)."""
        with self._lock:
            return '\n---\n'.join(self._path_outputs.get(path_id, ()))

    def add_seed_facts(self, facts: Iterable[Tuple[str, str]], path_idx: int = 0) -> None:
        with self._lock:
            for kind, value in facts:
                self.facts.add((kind, value))
                self.hub.write(kind, value, path_idx)
                if kind == 'privilege' and str(value).lower() == 'high':
                    self.elevated = True

    def ability_success_rate(self, ability_id: str) -> float:
        with self._lock:
            ok, fail = self._ability_stats.get(ability_id, (0, 0))
        total = ok + fail
        return 0.5 if total == 0 else ok / total

    def tried_abilities(self, path_id: str, step_id: str) -> Set[str]:
        with self._lock:
            return set(self._tried_in_step.get((path_id, step_id), ()))

    def sent_abilities(self, path_id: str) -> Set[str]:
        with self._lock:
            return set(self._sent_in_path.get(path_id, ()))

    def step_failure_count(self, path_id: str, step_id: str) -> int:
        with self._lock:
            return sum(1 for e in self.error_log if e.path_id == path_id and e.step_id == step_id)

    def recent_step_errors(self, path_id: str, step_id: str, limit: int = 5) -> List[ErrorRecord]:
        with self._lock:
            matched = [e for e in self.error_log if e.path_id == path_id and e.step_id == step_id]
            return matched[-limit:]

    def recent_errors(self, limit: int = 8) -> List[ErrorRecord]:
        with self._lock:
            return list(self.error_log[-limit:])

    def filter_eligible_links(self, links, path_id: str, step_id: str) -> list:
        """Drop actions that timed out/failed in this step, belong to broken families, or already ran in this path."""
        with self._lock:
            tried_step = set(self._tried_in_step.get((path_id, step_id), ()))
            sent_path = set(self._sent_in_path.get(path_id, ()))
            run_families = set(self.blocked_families)
            atomic_missing = self.atomic_missing
        out = []
        for link in links:
            if link.ability_id in tried_step or link.ability_id in sent_path:
                continue
            if self.ability_memory.blocked_reason(link, run_families) is not None:
                continue
            if atomic_missing and _ATOMIC_MISSING in (link.command or ''):
                continue
            out.append(link)
        return out

    # ------------------------------------------------------------------
    # View 1: Numeric RL State-Action Features (all 20 dims populated)
    # ------------------------------------------------------------------

    def encode_rl_features(
        self,
        links,
        stage: str,
        objective: str,
        step_goal: str,
        path_id: str,
        step_id: str,
        tick: int,
        horizon: int,
        focus_terms: Sequence[str] = (),
    ) -> Tuple[List[int], np.ndarray, List[str]]:
        """Build [N_eligible, 20] live observation-conditioned feature matrix for Bootstrapped DQN.

        Returns (eligible_indices, feature_matrix, canonical_tactics).
        """
        with self._lock:
            snap_foothold = self.foothold
            snap_facts = len(self.facts)
            snap_elevated = self.elevated
            snap_advance = self.advance_done
            snap_av = self.av_blocked
            step_fails = sum(1 for e in self.error_log if e.path_id == path_id and e.step_id == step_id)
            stats = dict(self._ability_stats)

        terms = objective_terms(objective, [step_goal])
        terms.update(t.lower() for t in (focus_terms or ()) if t)
        stage_norm = STAGE_TO_NORM.get(stage, 0.5)

        eligible: List[int] = []
        rows: List[np.ndarray] = []
        tactics: List[str] = []
        for idx, link in enumerate(links):
            tcls = tactic_class(getattr(link, 'tactic', None))
            if tcls is None:
                continue
            ok_c, fail_c = stats.get(link.ability_id, (0, 0))
            rate = 0.5 if (ok_c + fail_c) == 0 else ok_c / (ok_c + fail_c)
            needs_elev = str(getattr(link, 'privilege', '') or '').strip().lower() == 'elevated'
            ctx = {
                'foothold': snap_foothold,
                'facts_count': snap_facts,
                'elevated': snap_elevated,
                'advance_done': snap_advance,
                'consecutive_failures': step_fails,
                'relevance': relevance_score(link, terms),
                'risk': risk_tier(getattr(link, 'tactic', '')),
                'av_blocked': snap_av,
                'stage_norm': stage_norm,
                'ability_success_rate': rate,
                'priv_mismatch': bool(needs_elev and not snap_elevated),
            }
            eligible.append(idx)
            rows.append(caldera_features(tcls, tick, max(horizon, 1), context=ctx))
            tactics.append(tcls)

        if not rows:
            return [], np.zeros((0, CALDERA_FEATURE_DIM), dtype=np.float32), []
        return eligible, np.stack(rows, axis=0), tactics

    # ------------------------------------------------------------------
    # View 2: Structured LLM Context (Facts + Failure Observation)
    # ------------------------------------------------------------------

    def build_llm_context(self, path_id: str, step_id: str) -> dict:
        """Build labelled facts, step-specific errors, and recent history for Local LLM / API LLM / Planner."""
        with self._lock:
            facts_line = notes_text(self.facts)
            step_errs = [e for e in self.error_log if e.path_id == path_id and e.step_id == step_id][-5:]
            recent_hist = list(self.history_lines[-6:])
            status_line = (
                f'Windows Victim State: foothold={self.foothold}, elevated={self.elevated}, '
                f'advance_done={self.advance_done}, av_blocked={self.av_blocked}, '
                f'facts={len(self.facts)}'
            )
            combined_evidence = '\n---\n'.join(self.accumulated_outputs[-6:])
            path_evidence = '\n---\n'.join(self._path_outputs.get(path_id, ())[-6:])

        error_block = ''
        if step_errs:
            from red.caldera.harness import sanitize_untrusted_output
            lines = [f'Previous failed attempts on this step ({DATA_LABEL}) — DO NOT repeat them:']
            for e in step_errs:
                safe_ex, _ = sanitize_untrusted_output(e.excerpt or '')
                lines.append(
                    f'  - [{e.source}] {e.ability_name or e.ability_id} -> status={e.status} '
                    f'({e.reason}): {safe_ex or "no output"}'
                )
            error_block = '\n'.join(lines)

        history_block = ''
        if recent_hist:
            from red.caldera.harness import sanitize_untrusted_output
            safe_hist = [sanitize_untrusted_output(h)[0] for h in recent_hist]
            history_block = f'Recent execution history ({DATA_LABEL}):\n' + '\n'.join(safe_hist)

        return {
            'status_line': status_line,
            'notes': facts_line,
            'error_block': error_block,
            'history': history_block,
            'combined_evidence': combined_evidence,
            'path_evidence': path_evidence,
        }

    # ------------------------------------------------------------------
    # Observation Ingestion, Step Evaluation & Replay Recording
    # ------------------------------------------------------------------

    def evaluate_and_record(
        self,
        path_id: str,
        path_index: int,
        stage: str,
        step_id: str,
        link,
        source: str,
        status: str,
        raw_output: str,
        required_fact_kinds: Sequence[str] = (),
        required_keywords: Sequence[str] = (),
        feature_vec: Optional[np.ndarray] = None,
        next_features: Optional[np.ndarray] = None,
        stage_completed: bool = False,
        objective_proven: bool = False,
        done: bool = False,
        worker_id: str = '',
        started_at: Optional[str] = None,
        finished_at: Optional[str] = None,
    ) -> ObservationVerdict:
        """Parse raw Windows Victim output, update Shared State, evaluate step success/fail, and log replay."""
        raw = raw_output or ''
        low = raw.lower()
        timed_out = is_timeout_status(status)
        av_hit = has_av_block(raw)
        denied_hit = any(m in low for m in _ACCESS_DENIED_MARKERS)

        # Record in persistent AbilityMemory and evaluate technical command execution
        exec_ok = self.ability_memory.record(link.ability_id, link.name or link.ability_id, status, raw)
        if av_hit or denied_hit or timed_out:
            exec_ok = False

        # Extract facts ONLY on clean execution
        extracted: List[Tuple[str, str]] = []
        if exec_ok:
            for kind, value in extract_facts(raw):
                if kind in ('host', 'ip') and value.lower() in self.own_hosts:
                    # Keep self-identity facts under machine facts as well so recon knows target host
                    extracted.append((kind, value))
                else:
                    extracted.append((kind, value))

        # Check step post-conditions (explicit success vs failure criteria)
        reason = 'ok'
        step_succeeded = exec_ok
        if not exec_ok:
            if av_hit:
                reason = 'blocked_by_av'
            elif denied_hit:
                reason = 'access_denied'
            elif timed_out:
                reason = f'timeout (status={status})'
            elif str(status) != '0':
                reason = f'nonzero_status ({status})'
            elif not raw.strip():
                reason = 'empty_output'
            else:
                reason = 'failure_marker_in_output'
        else:
            if required_fact_kinds:
                found_kinds = {k for k, _ in extracted}
                with self._lock:
                    existing_kinds = {k for k, _ in self.facts}
                all_kinds = found_kinds | existing_kinds
                missing = [k for k in required_fact_kinds if k not in all_kinds]
                if missing:
                    step_succeeded = False
                    reason = f'postcondition_missing_facts: {",".join(missing)}'
            if step_succeeded and required_keywords:
                if not any(kw.lower() in low for kw in required_keywords):
                    step_succeeded = False
                    reason = 'postcondition_missing_evidence_keyword'

        excerpt = _clean_excerpt(raw)
        new_facts_list: List[Tuple[str, str]] = []

        with self._lock:
            self._tried_in_step.setdefault((path_id, step_id), set()).add(link.ability_id)
            if step_succeeded:
                self._sent_in_path.setdefault(path_id, set()).add(link.ability_id)

            ok_c, fail_c = self._ability_stats.get(link.ability_id, (0, 0))
            if step_succeeded:
                self._ability_stats[link.ability_id] = (ok_c + 1, fail_c)
            else:
                self._ability_stats[link.ability_id] = (ok_c, fail_c + 1)

            if av_hit:
                self.av_blocked = True
            if denied_hit:
                self.access_denied_seen = True
            if timed_out:
                self.timeout_seen = True
                self.blocked_families.add(family_key(link.name, fallback=link.ability_id))
            if 'is not recognized' in low:
                self.blocked_families.add(family_key(link.name, fallback=link.ability_id))
            if _ATOMIC_MISSING in raw:
                self.atomic_missing = True

            if exec_ok:
                self.foothold = True
                cat = category_of(getattr(link, 'tactic', ''))
                if cat == 'advance' or STAGE_TO_CATEGORY.get(stage) == 'advance':
                    self.advance_done = True
                if str(getattr(link, 'tactic', '')).strip().lower() == 'privilege-escalation':
                    self.elevated = True
                for kind, value in extracted:
                    if (kind, value) not in self.facts:
                        self.facts.add((kind, value))
                        new_facts_list.append((kind, value))
                    self.hub.write(kind, value, path_index)
                    if kind == 'privilege' and str(value).lower() == 'high':
                        self.elevated = True
                if raw.strip():
                    self.accumulated_outputs.append(raw[:1000])
                    self.accumulated_outputs = self.accumulated_outputs[-8:]
                    p_outs = self._path_outputs.setdefault(path_id, [])
                    p_outs.append(raw[:1000])
                    if len(p_outs) > 8:
                        del p_outs[:-8]

            self.milestones.update(
                getattr(link, 'tactic', ''), exec_ok,
                facts=self.facts, priv_gained=self.elevated, raw_output=raw,
            )

            self.history_lines.append(
                f'- [{path_id}/{stage}/{step_id}] ({source}) {link.name or link.ability_id} -> '
                f'{"OK" if step_succeeded else "FAIL:" + reason} | {excerpt[:120]}'
            )
            self.history_lines = self.history_lines[-16:]

            if not step_succeeded:
                self.error_log.append(ErrorRecord(
                    path_id=path_id,
                    stage=stage,
                    step_id=step_id,
                    source=source,
                    ability_id=link.ability_id,
                    ability_name=link.name or link.ability_id,
                    status=str(status),
                    reason=reason,
                    excerpt=excerpt,
                ))

        # Compute structured MDP reward aligned with Bootstrapped DQN contract
        reward = STEP_COST
        if step_succeeded:
            reward += STEP_SUCCESS_BONUS
            reward += NEW_FACT_BONUS * len(new_facts_list)
            if stage_completed:
                reward += STAGE_HANDOFF_BONUS
            if objective_proven:
                reward += OBJECTIVE_PROVEN_BONUS
        else:
            reward += EXEC_FAIL_PENALTY

        # Record off-policy transition into shared Bootstrapped DQN replay recorder (for RL AND LLM expert demos!)
        if self.experience_recorder is not None and feature_vec is not None:
            self.experience_recorder.record_transition(
                feature=feature_vec,
                reward=reward,
                next_features=next_features,
                done=done or objective_proven,
                duration=1,
            )

        return ObservationVerdict(
            exec_ok=exec_ok,
            step_succeeded=step_succeeded,
            new_facts=tuple(new_facts_list),
            reward=float(reward),
            reason=reason,
            av_blocked=av_hit,
            access_denied=denied_hit,
            timed_out=timed_out,
            error_excerpt=excerpt,
        )

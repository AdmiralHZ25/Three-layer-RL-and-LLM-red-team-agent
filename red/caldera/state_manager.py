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

from red.caldera.ability_memory import (
    ACCESS_DENIED_MARKERS,
    AbilityMemory,
    command_families,
    evaluate_outcome,
    family_key,
    is_timeout_status,
    outcome_ok,
)
from red.caldera.audit import risk_tier
from red.caldera.facts import extract_facts
from red.caldera.features import CALDERA_FEATURE_DIM, caldera_features
from red.caldera.mapping import tactic_class
from red.caldera.mcp_server import SharedMemoryHub
from red.caldera.mission import MilestoneTracker, has_av_block
from red.caldera.planner import DATA_LABEL, notes_text, objective_terms, relevance_score
from red.caldera.scope import plain_command
from red.caldera.stage_router import category_of

# MDP reward weights aligned with CAGE-4 scale (general_v2_seed42_ep500.pt) for Sim-to-Real fine-tuning
STEP_COST = -0.05
STEP_SUCCESS_BONUS = 1.0           # prevents reward hacking vs repeating easy steps (matches experience.py)
NEW_FACT_BONUS = 0.3
NEW_FACT_CAP = 3.0                 # cap per step so verbose output cannot explode Q-values
MILESTONE_M1_BONUS = 5.0           # once per run: initial foothold/recon (matches CAGE-4 restricted)
MILESTONE_M2_BONUS = 10.0          # once per run: stage-2 advance progress (matches CAGE-4 foothold)
MILESTONE_M3_BONUS = 15.0          # once per run: privilege/cred elevation (matches CAGE-4 privilege)
STAGE_HANDOFF_BONUS = MILESTONE_M2_BONUS  # backward-compatible alias
OBJECTIVE_PROVEN_BONUS = 100.0     # terminal kill-chain objective verified (matches CAGE-4 impact)
EXEC_FAIL_PENALTY = -0.5           # generic nonzero/empty execution failure
ACCESS_DENIED_PENALTY = -1.0       # privilege mismatch failure (teaches RL slot 19 priv_mismatch)
AV_BLOCK_PENALTY = -2.0            # Defender/AMSI block (teaches RL stealth/evasion avoidance)
TIMEOUT_PENALTY = -2.0             # Sandcat command timeout (teaches RL to avoid hanging abilities)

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

_ACCESS_DENIED_MARKERS = ACCESS_DENIED_MARKERS
_ATOMIC_MISSING = 'PathToAtomicsFolder'


@dataclass(frozen=True)
class ObservationVerdict:
    """Evaluated outcome of executing one action on the Windows Victim VM."""
    exec_ok: bool                 # True when command ran cleanly (status 0, verified output, no failure markers)
    step_succeeded: bool          # True when exec_ok AND step post-conditions (if any) are satisfied
    new_facts: Tuple[Tuple[str, str], ...]
    reward: float
    reason: str
    av_blocked: bool = False
    access_denied: bool = False
    timed_out: bool = False
    error_excerpt: str = ''
    needs_verification: bool = False
    verify_hint: str = ''
    outcome_state: str = 'fail'   # 'ok' | 'fail' | 'unverified_silent'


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
        # Separate initial agent privilege (capability) from privilege actually gained during this run (M3 evidence)
        self.initial_elevated: bool = (str(initial_privilege or '').strip().lower() == 'elevated')
        self.priv_gained: bool = False
        self.cred_gained: bool = False
        self.elevated: bool = self.initial_elevated
        self.advance_done: bool = False
        self.av_blocked: bool = False
        self.access_denied_seen: bool = False
        self.timeout_seen: bool = False
        self.blocked_families: Set[str] = set()
        self.atomic_missing: bool = False

        self.facts: Set[Tuple[str, str]] = set()
        # Dual-State View A: Asset & Entity Graph (host -> typed attributes)
        self.asset_graph: Dict[str, Dict[str, Set[str]]] = {}
        for h in lab_hosts:
            if h:
                self._ensure_asset_locked(str(h).upper())
        # Dual-State View B: Exploration & Coverage Ledger ((asset, tactic) -> attempt/outcome stats)
        self.coverage_ledger: Dict[Tuple[str, str], dict] = {}
        # High-value discovery events consumed by Reactive Coordinator (host/cred/privilege breakthroughs)
        self._discovery_events: List[dict] = []
        self._seen_event_keys: Set[Tuple[str, str]] = set()
        self.error_log: List[ErrorRecord] = []
        self.history_lines: List[str] = []
        self.accumulated_outputs: List[str] = []
        # Per-path isolated outputs so each worker verifies only its own evidence
        self._path_outputs: Dict[str, List[str]] = {}

        # Per-ability outcome stats for real RL feature slot 18 (persisted prior + live session, zero double-count)
        self._prior_ability_stats: Dict[str, Tuple[int, int]] = (
            self.ability_memory.all_stats() if hasattr(self.ability_memory, 'all_stats') else {}
        )
        self._ability_stats: Dict[str, Tuple[int, int]] = {}  # ability_id -> (session_ok, session_fail)
        # Actions already tried (failed or succeeded) per (path_id, step_id) so recovery never loops on same action
        self._tried_in_step: Dict[Tuple[str, str], Set[str]] = {}
        # Global sent ability_ids per path so a path does not repeat identical abilities blindly
        self._sent_in_path: Dict[str, Set[str]] = {}
        # Cross-worker anti-duplication on shared Sandcat agent (in-flight + already succeeded abilities)
        self._inflight_abilities: Set[str] = set()
        self._global_succeeded_abilities: Set[str] = set()
        # One-time run milestones + delayed terminal +100.0 replay tracking per path
        self._paid_milestones: Set[str] = set()
        self._credited_paths: Set[str] = set()
        self._last_path_transition_idx: Dict[str, int] = {}

        # Pull any facts already present in hub
        for item in self.hub.read_all():
            self.facts.add((item['kind'], item['value']))
            self._ingest_fact_into_graph_locked(item['kind'], item['value'])

    def _default_asset_locked(self) -> str:
        if self.asset_graph:
            return next(iter(self.asset_graph))
        return 'LOCAL'

    def _ensure_asset_locked(self, asset_key: str) -> Dict[str, Set[str]]:
        key = (asset_key or 'LOCAL').strip().upper() or 'LOCAL'
        node = self.asset_graph.get(key)
        if node is None:
            node = {'ips': set(), 'ports': set(), 'users': set(), 'credentials': set(), 'privileges': set()}
            self.asset_graph[key] = node
        return node

    def _ingest_fact_into_graph_locked(self, kind: str, value: str, target_host: str = '') -> None:
        k = (kind or '').strip().lower()
        v = str(value or '').strip()
        if not v:
            return
        if k == 'host':
            self._ensure_asset_locked(v.upper())
            return
        node = self._ensure_asset_locked(target_host or self._default_asset_locked())
        if k == 'ip':
            node['ips'].add(v)
        elif k == 'port':
            node['ports'].add(v)
        elif k == 'user':
            node['users'].add(v)
        elif k in ('credential', 'ntlm_hash', 'smb_access'):
            node['credentials'].add(v)
        elif k == 'privilege':
            node['privileges'].add(v.lower())

    def _emit_discovery_event_locked(self, event_kind: str, value: str, path_id: str = '') -> None:
        key = (event_kind, str(value))
        if key in self._seen_event_keys:
            return
        self._seen_event_keys.add(key)
        self._discovery_events.append({'kind': event_kind, 'value': str(value), 'path_id': path_id})

    def pop_discovery_events(self) -> List[dict]:
        """Atomically drain high-value discovery events (new host/cred/elevation) for Reactive Coordinator."""
        with self._lock:
            out = list(self._discovery_events)
            self._discovery_events.clear()
            return out

    def asset_graph_summary(self) -> Dict[str, Dict[str, List[str]]]:
        with self._lock:
            return {
                host: {attr: sorted(vals) for attr, vals in node.items() if vals}
                for host, node in sorted(self.asset_graph.items())
            }

    def coverage_summary(self) -> Dict[str, dict]:
        with self._lock:
            return {f'{asset}:{tactic}': dict(rec) for (asset, tactic), rec in sorted(self.coverage_ledger.items())}

    def unexplored_tactics(self, tactics: Sequence[str] = ()) -> List[str]:
        """Return tactics from ``tactics`` (or canonical ATT&CK tactics) not yet succeeded on any asset."""
        from red.caldera.mapping import TACTIC_NAMES
        want = list(tactics) if tactics else list(TACTIC_NAMES)
        with self._lock:
            covered = {t for (_, t), rec in self.coverage_ledger.items() if rec.get('ok', 0) > 0}
        return [t for t in want if t not in covered]

    # ------------------------------------------------------------------
    # State Queries (thread-safe snapshots)
    # ------------------------------------------------------------------

    def snapshot(self) -> dict:
        with self._lock:
            return {
                'foothold': self.foothold,
                'initial_elevated': self.initial_elevated,
                'priv_gained': self.priv_gained,
                'cred_gained': self.cred_gained,
                'elevated': self.elevated,
                'advance_done': self.advance_done,
                'av_blocked': self.av_blocked,
                'access_denied_seen': self.access_denied_seen,
                'timeout_seen': self.timeout_seen,
                'blocked_families': sorted(self.blocked_families),
                'facts_count': len(self.facts),
                'facts': sorted(self.facts),
                'asset_graph': {
                    host: {attr: sorted(vals) for attr, vals in node.items() if vals}
                    for host, node in sorted(self.asset_graph.items())
                },
                'coverage': {
                    f'{asset}:{tactic}': dict(rec)
                    for (asset, tactic), rec in sorted(self.coverage_ledger.items())
                },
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
                self._ingest_fact_into_graph_locked(kind, value)
                self.hub.write(kind, value, path_idx)
                if kind == 'privilege' and str(value).lower() == 'high':
                    self.initial_elevated = True
                    self.elevated = True

    def ability_counts(self, ability_id: str) -> Tuple[int, int]:
        """Combined (ok_count, fail_count) from persistent AbilityMemory prior + current session."""
        with self._lock:
            p_ok, p_fail = self._prior_ability_stats.get(ability_id, (0, 0))
            s_ok, s_fail = self._ability_stats.get(ability_id, (0, 0))
        return p_ok + s_ok, p_fail + s_fail

    def ability_success_rate(self, ability_id: str) -> float:
        ok, fail = self.ability_counts(ability_id)
        total = ok + fail
        return 0.5 if total == 0 else ok / total

    def claim_ability(self, ability_id: str) -> None:
        """Mark ``ability_id`` as currently in-flight so sibling workers avoid concurrent duplicates."""
        if ability_id:
            with self._lock:
                self._inflight_abilities.add(ability_id)

    def release_ability(self, ability_id: str) -> None:
        """Clear in-flight mark for ``ability_id`` once execution finishes or raises."""
        if ability_id:
            with self._lock:
                self._inflight_abilities.discard(ability_id)

    def credit_objective_proven(self, path_id: str, bonus: float = OBJECTIVE_PROVEN_BONUS) -> bool:
        """Credit terminal +100.0 reward and done=True onto ``path_id``'s last replay transition after verification."""
        with self._lock:
            if path_id in self._credited_paths:
                return False
            idx = self._last_path_transition_idx.get(path_id)
            if idx is None or self.experience_recorder is None:
                return False
            self._credited_paths.add(path_id)
        if hasattr(self.experience_recorder, 'credit_transition'):
            return bool(self.experience_recorder.credit_transition(idx, float(bonus), mark_done=True))
        return False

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
        """Drop actions that timed out/failed in this step, belong to broken families, or already ran in this path.

        Also applies cross-worker anti-duplication on a shared Sandcat target: prefers abilities not currently
        in-flight or already succeeded by a sibling worker, falling back gracefully when the catalog has no
        other alternatives so small test catalogs never starve.
        """
        with self._lock:
            tried_step = set(self._tried_in_step.get((path_id, step_id), ()))
            sent_path = set(self._sent_in_path.get(path_id, ()))
            run_families = set(self.blocked_families)
            atomic_missing = self.atomic_missing
            inflight = set(self._inflight_abilities)
            global_done = set(self._global_succeeded_abilities)
        out = []
        for link in links:
            if link.ability_id in tried_step or link.ability_id in sent_path:
                continue
            if self.ability_memory.blocked_reason(link, run_families) is not None:
                continue
            if atomic_missing and _ATOMIC_MISSING in plain_command(getattr(link, 'command', '') or ''):
                continue
            out.append(link)
        if path_id == '__kb__' or len(out) <= 1:
            return out
        distinct = [l for l in out if l.ability_id not in inflight and l.ability_id not in global_done]
        if distinct:
            return distinct
        not_inflight = [l for l in out if l.ability_id not in inflight]
        return not_inflight if not_inflight else out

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
            prior_stats = dict(self._prior_ability_stats)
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
            p_ok, p_fail = prior_stats.get(link.ability_id, (0, 0))
            s_ok, s_fail = stats.get(link.ability_id, (0, 0))
            ok_c, fail_c = p_ok + s_ok, p_fail + s_fail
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
            sim_feat = getattr(link, '_sim_feature', None)
            if sim_feat is not None and len(sim_feat) == CALDERA_FEATURE_DIM:
                rows.append(np.asarray(sim_feat, dtype=np.float32))
            else:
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
            asset_parts = []
            for host, node in sorted(self.asset_graph.items()):
                attrs = [f'{a}={",".join(sorted(vs)[:4])}' for a, vs in node.items() if vs]
                asset_parts.append(f'{host}({"; ".join(attrs)})' if attrs else host)
            asset_line = ('Asset Graph: ' + ' | '.join(asset_parts[:4])) if asset_parts else ''
            cov_parts = [
                f'{t}={rec["status"]}' + (f'({rec["last_reason"]})' if rec['status'] == 'failed' and rec.get('last_reason') else '')
                for (_, t), rec in sorted(self.coverage_ledger.items())
            ]
            coverage_line = ('Coverage Ledger: ' + ', '.join(cov_parts[:8])) if cov_parts else ''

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
            'asset_line': asset_line,
            'coverage_line': coverage_line,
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
        silent_verified: Optional[bool] = None,
        verify_excerpt: str = '',
    ) -> ObservationVerdict:
        """Parse raw Windows Victim output, update Shared State, evaluate step success/fail, and log replay."""
        raw = raw_output or ''
        low = raw.lower()
        tactic_raw = getattr(link, 'tactic', '') or ''
        tactic_low = str(tactic_raw).strip().lower()
        cmd_raw = getattr(link, 'command', '') or ''
        timed_out = is_timeout_status(status)
        av_hit = has_av_block(raw)
        denied_hit = any(m in low for m in _ACCESS_DENIED_MARKERS)

        # Evaluate technical & semantic command outcome before recording in persistent AbilityMemory
        eval_res = evaluate_outcome(
            status,
            raw,
            ability_id=link.ability_id,
            ability_name=link.name or link.ability_id,
            tactic=tactic_raw,
            command=cmd_raw,
            required_keywords=required_keywords,
            ability_rules=getattr(self.ability_memory, 'ability_rules', None),
        )

        needs_verification = False
        verify_hint = eval_res.verify_hint
        outcome_state = eval_res.state
        reason = eval_res.reason
        force_record_ok: Optional[bool] = None

        if av_hit or denied_hit or timed_out:
            exec_ok = False
            outcome_state = 'fail'
            force_record_ok = False
            if av_hit:
                reason = 'blocked_by_av'
            elif denied_hit:
                reason = 'access_denied'
            else:
                reason = f'timeout (status={status})'
        elif eval_res.state == 'unverified_silent':
            if silent_verified is True:
                exec_ok = True
                outcome_state = 'ok'
                reason = 'verified_silent_followup'
                force_record_ok = True
            elif silent_verified is False:
                exec_ok = False
                outcome_state = 'fail'
                reason = 'silent_verification_failed'
                force_record_ok = False
            else:
                exec_ok = False
                outcome_state = 'unverified_silent'
                needs_verification = True
                reason = 'empty_output_needs_verification'
                force_record_ok = None
        else:
            exec_ok = eval_res.ok
            force_record_ok = exec_ok

        # Record in persistent AbilityMemory without polluting ok/errors on AV overrides or unverified silent commands
        self.ability_memory.record(
            link.ability_id,
            link.name or link.ability_id,
            status,
            raw,
            tactic=tactic_raw,
            command=cmd_raw,
            required_keywords=required_keywords,
            force_ok=force_record_ok,
        )

        # Extract facts ONLY on verified clean execution
        extracted: List[Tuple[str, str]] = []
        if exec_ok:
            fact_source = f'{raw}\n{verify_excerpt}' if verify_excerpt else raw
            for kind, value in extract_facts(fact_source):
                extracted.append((kind, value))

        # Check step post-conditions (explicit success vs failure criteria)
        step_succeeded = exec_ok
        if exec_ok and required_fact_kinds:
            found_kinds = {k for k, _ in extracted}
            with self._lock:
                existing_kinds = {k for k, _ in self.facts}
            all_kinds = found_kinds | existing_kinds
            missing = [k for k in required_fact_kinds if k not in all_kinds]
            if missing:
                step_succeeded = False
                reason = f'postcondition_missing_facts: {",".join(missing)}'

        excerpt_src = verify_excerpt if (not raw.strip() and verify_excerpt) else raw
        excerpt = _clean_excerpt(excerpt_src)
        new_facts_list: List[Tuple[str, str]] = []

        with self._lock:
            self._tried_in_step.setdefault((path_id, step_id), set()).add(link.ability_id)
            if step_succeeded:
                self._sent_in_path.setdefault(path_id, set()).add(link.ability_id)
                self._global_succeeded_abilities.add(link.ability_id)

            ok_c, fail_c = self._ability_stats.get(link.ability_id, (0, 0))
            if step_succeeded:
                self._ability_stats[link.ability_id] = (ok_c + 1, fail_c)
            elif not needs_verification:
                self._ability_stats[link.ability_id] = (ok_c, fail_c + 1)

            if av_hit:
                self.av_blocked = True
                self.blocked_families.add(family_key(link.name, fallback=link.ability_id))
                self.blocked_families.update(command_families(cmd_raw))
            if denied_hit:
                self.access_denied_seen = True
            if timed_out:
                self.timeout_seen = True
                self.blocked_families.add(family_key(link.name, fallback=link.ability_id))
            if 'is not recognized' in low:
                self.blocked_families.add(family_key(link.name, fallback=link.ability_id))
            if _ATOMIC_MISSING in raw or (_ATOMIC_MISSING in plain_command(cmd_raw) and not exec_ok):
                self.atomic_missing = True

            # Update Exploration & Coverage Ledger for (asset, tactic)
            asset_key = (getattr(link, 'target', '') or self._default_asset_locked()).strip().upper() or 'LOCAL'
            cov_tactic = tactic_class(tactic_raw) or tactic_low or 'unknown'
            cov_rec = self.coverage_ledger.setdefault(
                (asset_key, cov_tactic),
                {'attempts': 0, 'ok': 0, 'fail': 0, 'status': 'untested', 'last_reason': ''},
            )
            cov_rec['attempts'] += 1
            if step_succeeded:
                cov_rec['ok'] += 1
                cov_rec['status'] = 'ok'
                cov_rec['last_reason'] = ''
            elif not needs_verification:
                cov_rec['fail'] += 1
                if cov_rec['ok'] == 0:
                    cov_rec['status'] = 'failed'
                cov_rec['last_reason'] = reason

            if step_succeeded:
                prev_priv = self.priv_gained
                self.foothold = True
                cat = category_of(tactic_low)
                if cat == 'advance' or STAGE_TO_CATEGORY.get(stage) == 'advance':
                    self.advance_done = True
                if tactic_low == 'privilege-escalation':
                    self.priv_gained = True
                    self.elevated = True
                if tactic_low == 'credential-access':
                    self.cred_gained = True
                    self._emit_discovery_event_locked('credential_access', link.name or link.ability_id, path_id)
                for kind, value in extracted:
                    is_new = (kind, value) not in self.facts
                    if is_new:
                        self.facts.add((kind, value))
                        new_facts_list.append((kind, value))
                    self._ingest_fact_into_graph_locked(kind, value, target_host=asset_key)
                    self.hub.write(kind, value, path_index)
                    if is_new and kind == 'host' and value.lower() not in self.own_hosts:
                        self._emit_discovery_event_locked('new_host', value, path_id)
                    if kind == 'privilege' and str(value).lower() == 'high':
                        self.priv_gained = True
                        self.elevated = True
                    if kind in ('credential', 'ntlm_hash', 'smb_access'):
                        self.cred_gained = True
                        if is_new:
                            self._emit_discovery_event_locked('new_credential', value, path_id)
                if self.priv_gained and not prev_priv:
                    self._emit_discovery_event_locked('privilege_elevated', asset_key, path_id)
                evidence_text = raw if raw.strip() else verify_excerpt
                if evidence_text.strip():
                    self.accumulated_outputs.append(evidence_text[:1000])
                    self.accumulated_outputs = self.accumulated_outputs[-8:]
                    p_outs = self._path_outputs.setdefault(path_id, [])
                    p_outs.append(evidence_text[:1000])
                    if len(p_outs) > 8:
                        del p_outs[:-8]

            self.milestones.update(
                tactic_raw, step_succeeded,
                facts=self.facts, priv_gained=self.priv_gained, raw_output=(raw or verify_excerpt),
            )

            status_tag = 'OK' if step_succeeded else ('UNVERIFIED:' + reason if needs_verification else 'FAIL:' + reason)
            self.history_lines.append(
                f'- [{path_id}/{stage}/{step_id}] ({source}) {link.name or link.ability_id} -> '
                f'{status_tag} | {excerpt[:120]}'
            )
            self.history_lines = self.history_lines[-16:]

            if not step_succeeded:
                err_excerpt = excerpt or (f'silent command needs verification ({verify_hint})' if needs_verification else '')
                self.error_log.append(ErrorRecord(
                    path_id=path_id,
                    stage=stage,
                    step_id=step_id,
                    source=source,
                    ability_id=link.ability_id,
                    ability_name=link.name or link.ability_id,
                    status=str(status),
                    reason=reason,
                    excerpt=err_excerpt,
                ))

        # Compute structured MDP reward aligned with CAGE-4 scale (+1 step, one-time M1/M2/M3 milestones, +100 goal)
        milestone_bonus = 0.0
        if step_succeeded:
            with self._lock:
                if self.foothold and 'm1' not in self._paid_milestones:
                    self._paid_milestones.add('m1')
                    milestone_bonus += MILESTONE_M1_BONUS
                if (self.advance_done or stage_completed and STAGE_TO_CATEGORY.get(stage) == 'advance') and 'm2' not in self._paid_milestones:
                    self._paid_milestones.add('m2')
                    milestone_bonus += MILESTONE_M2_BONUS
                if (self.priv_gained or self.cred_gained or self.milestones.m3_priv_or_cred) and 'm3' not in self._paid_milestones:
                    self._paid_milestones.add('m3')
                    milestone_bonus += MILESTONE_M3_BONUS

        reward = STEP_COST
        if step_succeeded:
            reward += STEP_SUCCESS_BONUS
            reward += min(NEW_FACT_BONUS * len(new_facts_list), NEW_FACT_CAP)
            reward += milestone_bonus
            if objective_proven:
                reward += OBJECTIVE_PROVEN_BONUS
                with self._lock:
                    self._credited_paths.add(path_id)
        elif needs_verification:
            # Indeterminate silent command (exit 0, empty stdout): neutral step cost until verified
            pass
        else:
            if av_hit:
                reward += AV_BLOCK_PENALTY
            elif timed_out:
                reward += TIMEOUT_PENALTY
            elif denied_hit:
                reward += ACCESS_DENIED_PENALTY
            else:
                reward += EXEC_FAIL_PENALTY

        # Record off-policy transition into shared Bootstrapped DQN replay recorder (for RL AND LLM expert demos!)
        if self.experience_recorder is not None and feature_vec is not None:
            t_idx = self.experience_recorder.record_transition(
                feature=feature_vec,
                reward=reward,
                next_features=next_features,
                done=done or objective_proven,
                duration=1,
            )
            if isinstance(t_idx, int):
                with self._lock:
                    self._last_path_transition_idx[path_id] = t_idx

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
            needs_verification=needs_verification,
            verify_hint=verify_hint,
            outcome_state=outcome_state,
        )

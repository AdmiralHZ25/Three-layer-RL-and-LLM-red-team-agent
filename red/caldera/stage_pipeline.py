"""Stage-Pipelined Multi-Agent Architecture with Bootstrapped DQN + Local LLM + API LLM escalation.

Architecture (verified blueprint):
  1. ReconAgent (Fixed Script)      : deterministic initial target profiling on Windows Victim VM (via Caldera).
  2. KillChainPlanner (LLM)         : builds K distinct kill-chain paths (Path 1..K) and re-plans on failure feedback.
  3. Stage 1 / Stage 2 / Stage 3    : 3 concurrent deterministic StageWorker threads linked by handoff queues
                                      (Path Queue -> Stage 1 -> Q1->2 -> Stage 2 -> Q2->3 -> Stage 3) so Path 1, 2, 3
                                      execute simultaneously across stages (Pipeline Parallelism).
  4. Each Step in the Worker        : explicit deterministic if/else escalation:
                                        Bootstrapped DQN (Confident? -> Execute -> Fail?)
                                          -> Local LLM / Ollama logprobs (Confident? -> Execute -> Fail?)
                                          -> API LLM (Execute -> Fail? -> retry < max_retry -> Step Failed -> Planner).
  5. EnvironmentStateManager        : Single Source of Truth translating raw Windows Victim output into live 20-dim
                                      RL features, structured LLM facts/errors, MDP rewards, and off-policy replay.
"""
from __future__ import annotations

import inspect
import json
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from red import config as _cfg
from red.agents.confidence import ConfidenceGate
from red.caldera.agent_loop import HUMAN_STATUSES, offered_links
from red.caldera.apts import AuditChain, normalize_autonomy_level, risk_tier
from red.caldera.mapping import tactic_class
from red.caldera.planner import (
    CHOICE_MAX_TOKENS,
    PLAN_MAX_TOKENS,
    SHORTLIST_SIZE,
    evidence_in_output,
    objective_terms,
    parse_choice,
    parse_done,
    phrases_shown,
    required_phrases,
    shortlist,
    build_done_prompt,
)
from red.caldera.scope import Scope, ScopeViolation, scope_problem
from red.caldera.stage_router import CATEGORY_TACTICS, category_of
from red.caldera.state_manager import (
    STAGE_TO_CATEGORY,
    EnvironmentStateManager,
    ObservationVerdict,
)

PIPELINE_STAGES = ('stage1', 'stage2', 'stage3')
STAGE_ALIASES = {
    'stage1': ('stage1', 'recon', 'general'),
    'stage2': ('stage2', 'advance', 'general'),
    'stage3': ('stage3', 'impact', 'general'),
}
STAGE_TACTIC_WHITELISTS = {
    'stage1': CATEGORY_TACTICS['recon'],
    'stage2': CATEGORY_TACTICS['advance'],
    'stage3': CATEGORY_TACTICS['impact'],
}

_RECON_PRIORITY_KEYWORDS = (
    'whoami', 'user', 'hostname', 'system', 'os', 'ipconfig', 'network', 'netstat', 'port', 'service', 'discover',
)

_DEFAULT_VECTORS = (
    (
        'credential_registry',
        'Discover local user context, registry settings, and stored credential locations',
        'Harvest credentials or escalate privileges via registry/account weaknesses',
        'Verify objective / lab proof-of-impact using obtained access',
        ('user', 'credential', 'registry', 'password', 'system'),
        ('credential', 'password', 'privilege', 'registry', 'hash', 'sam', 'elevate'),
        ('impact', 'service', 'file', 'proof', 'exfil', 'data'),
    ),
    (
        'service_task',
        'Enumerate running services, processes, and scheduled tasks on target',
        'Exploit service/scheduled-task execution or privilege escalation path',
        'Demonstrate controlled impact on target service or marker artifact',
        ('service', 'process', 'task', 'schedule', 'port', 'network'),
        ('service', 'task', 'execution', 'privilege', 'elevate', 'bypass', 'evasion'),
        ('impact', 'service', 'stop', 'marker', 'proof', 'data'),
    ),
    (
        'share_file',
        'Enumerate local directories, network shares, and reachable lab hosts',
        'Pivot via local scripts, token/access abuse, or defense-evasion execution',
        'Prove highest reachable objective / data impact within lab scope',
        ('file', 'directory', 'share', 'host', 'network', 'discover'),
        ('execution', 'powershell', 'script', 'evasion', 'privilege', 'lateral'),
        ('impact', 'exfil', 'file', 'data', 'proof'),
    ),
)

_THINK_RE = re.compile(r'<think>.*?</think>', re.S | re.I)


# ---------------------------------------------------------------------------
# Structured Kill-Chain Data Contracts
# ---------------------------------------------------------------------------

@dataclass
class KillChainStep:
    step_id: str
    stage: str                              # 'stage1' | 'stage2' | 'stage3'
    goal: str
    focus_terms: Tuple[str, ...] = ()
    required_fact_kinds: Tuple[str, ...] = ()
    required_keywords: Tuple[str, ...] = ()
    target: str = ''


@dataclass
class KillChainPath:
    path_id: str
    path_index: int
    vector: str
    objective: str
    stages: Dict[str, List[KillChainStep]]  # keys: 'stage1', 'stage2', 'stage3'
    status: str = 'queued'                  # queued | running | completed | failed | cancelled
    failed_stage: Optional[str] = None
    failed_step_id: Optional[str] = None
    failed_reason: Optional[str] = None
    evidence: Optional[str] = None
    step_results: List[dict] = field(default_factory=list)


@dataclass
class StepOutcome:
    succeeded: bool
    source: Optional[str]                   # 'RL' | 'local_llm' | 'api_llm' | None
    ability_id: Optional[str] = None
    ability_name: Optional[str] = None
    status: Optional[str] = None
    raw_output: str = ''
    reward: float = 0.0
    reason: str = ''
    escalation_trace: List[str] = field(default_factory=list)
    attempts: int = 0


# ---------------------------------------------------------------------------
# 1. Recon Agent (Fixed / Deterministic Script)
# ---------------------------------------------------------------------------

class ReconAgent:
    """Fixed deterministic reconnaissance pass run once before the Planner generates kill-chain paths.

    Runs up to ``max_steps`` safe discovery abilities on the Windows Victim VM (via Caldera)
    without spending LLM tokens, populating EnvironmentStateManager with initial target facts.
    """

    def __init__(self, max_steps: int = 3, fact_threshold: int = 3, curated_ids=None, blocked_executors=()):
        self.max_steps = max(int(max_steps), 0)
        self.fact_threshold = max(int(fact_threshold), 1)
        self.curated_ids = curated_ids
        self.blocked_executors = blocked_executors

    @staticmethod
    def _rank_recon_links(links) -> list:
        def score(link):
            text = f'{link.name} {link.technique_id} {link.tactic}'.lower()
            hits = sum(1 for kw in _RECON_PRIORITY_KEYWORDS if kw in text)
            return (-hits, (link.name or link.ability_id).lower())
        return sorted(links, key=score)

    def run(self, client, state: EnvironmentStateManager, paw: str, lab_hosts: Sequence[str],
            stop_file: Optional[Path] = None, agent_privilege: Optional[str] = None, log=print) -> dict:
        if self.max_steps == 0:
            return {'steps_sent': 0, 'facts_count': state.snapshot()['facts_count'], 'stop': 'skipped'}
        sent = 0
        stop_reason = 'budget_used'
        with client.operation('red-recon-fixed') as op_id:
            for tick in range(1, self.max_steps + 1):
                if stop_file is not None and Path(stop_file).exists():
                    stop_reason = 'stop_file'
                    break
                if client.is_done(op_id):
                    stop_reason = 'operation_finished'
                    break
                if state.snapshot()['facts_count'] >= self.fact_threshold:
                    stop_reason = 'fact_threshold'
                    break
                raw_links = client.get_all_candidates(op_id, paw)
                filtered = offered_links(
                    raw_links,
                    tactic_whitelist=STAGE_TACTIC_WHITELISTS['stage1'],
                    curated_ids=self.curated_ids,
                    agent_privilege=agent_privilege,
                    blocked_executors=self.blocked_executors,
                )
                candidates = state.filter_eligible_links(filtered, path_id='recon_init', step_id=f'recon_{tick}')
                if not candidates:
                    stop_reason = 'no_recon_candidate'
                    break
                ranked = self._rank_recon_links(candidates)
                pick = ranked[0]
                allowed_ids = frozenset(c.ability_id for c in candidates)
                scope = Scope(paw=paw, lab_hosts=tuple(lab_hosts), allowed_abilities=allowed_ids,
                              max_steps=max(self.max_steps, 1), stop_file=stop_file)
                try:
                    scope.check_link(pick)
                except ScopeViolation as exc:
                    stop_reason = f'scope: {exc}'
                    break
                link_id = client.submit(op_id, pick, allowed=set(allowed_ids))
                status = client.wait(op_id, link_id)
                raw = client.get_link_result(op_id, link_id) or ''
                sent += 1
                verdict = state.evaluate_and_record(
                    path_id='recon_init', path_index=0, stage='stage1', step_id=f'recon_{tick}',
                    link=pick, source='recon_fixed', status=status, raw_output=raw,
                )
                log(f'[recon-fixed] step {tick}: {pick.name or pick.ability_id} -> status={status} '
                    f'ok={verdict.step_succeeded} new_facts={len(verdict.new_facts)}')
                if str(status) in HUMAN_STATUSES:
                    stop_reason = f'link status {status}'
                    break
        snap = state.snapshot()
        return {'steps_sent': sent, 'facts_count': snap['facts_count'], 'facts': snap['facts'], 'stop': stop_reason}


# ---------------------------------------------------------------------------
# 2. Planner Agent (LLM) — Multi-Path Kill-Chain Generation & Re-planning
# ---------------------------------------------------------------------------

def _default_path(path_index: int, objective: str, template_idx: int) -> KillChainPath:
    vec, g1, g2, g3, f1, f2, f3 = _DEFAULT_VECTORS[template_idx % len(_DEFAULT_VECTORS)]
    pid = f'path_{path_index}'
    return KillChainPath(
        path_id=pid,
        path_index=path_index,
        vector=vec,
        objective=objective,
        stages={
            'stage1': [KillChainStep(step_id=f'{pid}_s1_1', stage='stage1', goal=g1, focus_terms=f1)],
            'stage2': [KillChainStep(step_id=f'{pid}_s2_1', stage='stage2', goal=g2, focus_terms=f2)],
            'stage3': [KillChainStep(step_id=f'{pid}_s3_1', stage='stage3', goal=g3, focus_terms=f3)],
        },
    )


def parse_kill_chain_paths(text: str, objective: str, num_paths: int = 3, start_index: int = 1) -> List[KillChainPath]:
    """Parse structured multi-path LLM output:

        PATH 1 (vector_name):
        STAGE1: <goal>
        STAGE2: <goal>
        STAGE3: <goal>

    Any missing path/stage falls back cleanly to distinct built-in vectors so execution never stalls.
    """
    clean = _THINK_RE.sub('', text or '')
    blocks = re.split(r'(?im)^\s*PATH\s+\d+\s*(?:\(([^)]*)\))?\s*:?\s*$', clean)
    parsed: List[KillChainPath] = []
    # blocks pattern: [preamble, vector1, body1, vector2, body2, ...]
    if len(blocks) >= 3:
        for idx_pair in range(1, len(blocks) - 1, 2):
            vec = (blocks[idx_pair] or '').strip() or f'vector_{len(parsed) + 1}'
            body = blocks[idx_pair + 1] or ''
            stage_goals = {}
            for st_num, st_key in (('1', 'stage1'), ('2', 'stage2'), ('3', 'stage3')):
                m = re.search(rf'(?im)^\s*STAGE\s*{st_num}\s*[:\-]\s*(.+?)\s*$', body)
                if m and m.group(1).strip():
                    stage_goals[st_key] = m.group(1).strip()
            if stage_goals:
                p_idx = start_index + len(parsed)
                base = _default_path(p_idx, objective, p_idx - 1)
                pid = f'path_{p_idx}'
                stages = {}
                for st_key in PIPELINE_STAGES:
                    goal_txt = stage_goals.get(st_key, base.stages[st_key][0].goal)
                    terms = tuple(sorted(objective_terms(goal_txt))) or base.stages[st_key][0].focus_terms
                    stages[st_key] = [KillChainStep(
                        step_id=f'{pid}_{st_key}_1', stage=st_key, goal=goal_txt, focus_terms=terms,
                    )]
                parsed.append(KillChainPath(
                    path_id=pid, path_index=p_idx, vector=vec, objective=objective, stages=stages,
                ))
            if len(parsed) >= num_paths:
                break

    while len(parsed) < num_paths:
        p_idx = start_index + len(parsed)
        parsed.append(_default_path(p_idx, objective, p_idx - 1))
    return parsed


class KillChainPlanner:
    """LLM Planner generating K distinct kill-chain paths and re-planning upon Worker failure feedback."""

    def __init__(self, llm):
        self.llm = llm

    def generate_paths(self, objective: str, state: EnvironmentStateManager,
                       lab_hosts: Sequence[str], num_paths: int = 3) -> List[KillChainPath]:
        if self.llm is None or not hasattr(self.llm, 'complete'):
            return [_default_path(i + 1, objective, i) for i in range(num_paths)]
        ctx = state.build_llm_context('planner', 'init')
        prompt = '\n'.join(filter(None, [
            'You are the Strategic Planner Agent for an authorized Windows lab red-team assessment.',
            f'Mission objective: {objective}',
            f'Allowed target host(s): {", ".join(lab_hosts)}',
            ctx['status_line'],
            ctx['notes'],
            f'Design {num_paths} DISTINCT kill-chain paths (different attack vectors) to reach the objective.',
            'Each path has 3 stages: STAGE1 (Targeted Discovery/Prep), STAGE2 (Advance/PrivEsc/Creds), STAGE3 (Impact/Proof).',
            'Reply ONLY in this exact format:',
            'PATH 1 (vector_name):',
            'STAGE1: <step goal>',
            'STAGE2: <step goal>',
            'STAGE3: <step goal>',
            f'... up to PATH {num_paths}.',
        ]))
        res = self.llm.complete(prompt, num_predict=max(PLAN_MAX_TOKENS, 320))
        if not res.ok:
            return [_default_path(i + 1, objective, i) for i in range(num_paths)]
        return parse_kill_chain_paths(res.text, objective, num_paths=num_paths, start_index=1)

    def replan_after_failure(self, objective: str, failed_path: KillChainPath, failed_stage: str,
                             failed_reason: str, state: EnvironmentStateManager,
                             lab_hosts: Sequence[str], next_path_index: int) -> KillChainPath:
        if self.llm is None or not hasattr(self.llm, 'complete'):
            return _default_path(next_path_index, objective, next_path_index - 1)
        ctx = state.build_llm_context(failed_path.path_id, failed_path.failed_step_id or '')
        prompt = '\n'.join(filter(None, [
            'You are the Strategic Planner Agent receiving a Worker FAILURE report.',
            f'Mission objective: {objective}',
            f'Allowed target host(s): {", ".join(lab_hosts)}',
            f'Failed Path: {failed_path.path_id} (vector={failed_path.vector}) failed at {failed_stage}: {failed_reason}',
            ctx['status_line'],
            ctx['notes'],
            ctx['error_block'],
            'Create 1 NEW replacement kill-chain path using a DIFFERENT vector that avoids the failure above.',
            'Reply ONLY in this exact format:',
            f'PATH {next_path_index} (new_vector_name):',
            'STAGE1: <step goal>',
            'STAGE2: <step goal>',
            'STAGE3: <step goal>',
        ]))
        res = self.llm.complete(prompt, num_predict=PLAN_MAX_TOKENS)
        if not res.ok:
            return _default_path(next_path_index, objective, next_path_index - 1)
        paths = parse_kill_chain_paths(res.text, objective, num_paths=1, start_index=next_path_index)
        return paths[0]


# ---------------------------------------------------------------------------
# 3. Tiered Decision Selectors (Action Selection Layer)
# ---------------------------------------------------------------------------

class BootstrappedDQNSelector:
    """Tier 1: Stage-specialist Bootstrapped DQN + K-head Confidence Gate (tau >= theta, sigma <= delta)."""

    def __init__(self, agents: Dict[str, object], theta: float = 0.85, delta: float = 0.8, rel_delta: float = 0.25):
        self.agents = dict(agents or {})
        self.gate = ConfidenceGate(theta, delta)
        self.rel_delta = float(rel_delta)

    def _agent_for(self, stage: str):
        for key in STAGE_ALIASES.get(stage, (stage, 'general')):
            if key in self.agents and self.agents[key] is not None:
                return key, self.agents[key]
        return None, None

    def select(self, links, stage: str, state: EnvironmentStateManager, path_ctx: KillChainPath,
               step: KillChainStep, tick: int, horizon: int):
        """Returns (chosen_link_or_None, feature_vec_or_None, confident: bool, info: dict)."""
        agent_key, agent = self._agent_for(stage)
        if agent is None or not links:
            return None, None, False, {'source': 'RL', 'reason': 'no_rl_agent_or_candidates', 'gate_passed': False}

        eligible, feats, tactics = state.encode_rl_features(
            links, stage=stage, objective=path_ctx.objective, step_goal=step.goal,
            path_id=path_ctx.path_id, step_id=step.step_id, tick=tick, horizon=horizon,
            focus_terms=step.focus_terms,
        )
        if not eligible:
            return None, None, False, {'source': 'RL', 'stage_agent': agent_key,
                                       'reason': 'no_mapped_candidate', 'gate_passed': False}

        qm = agent.q_matrix(feats).detach().cpu().numpy().astype(np.float64)
        main_head = getattr(getattr(agent, 'cfg', None), 'main_head', 0)
        d = self.gate.decide(qm, main_head)
        pick = d['action']
        chosen_tactic = tactics[pick]
        head_picks = qm.argmax(axis=0)
        tau = float(d['tau'])
        tau_tactic = float(np.mean([tactics[int(p)] == chosen_tactic for p in head_picks]))
        q_mean = float(np.mean(qm[pick, :]))
        sigma = float(d['sigma'])
        sigma_rel = float(sigma / max(abs(q_mean), 1.0))

        confident = bool(
            tau >= self.gate.theta
            and (sigma <= self.gate.delta or sigma_rel <= self.rel_delta)
        )
        info = {
            'source': 'RL',
            'stage_agent': agent_key,
            'tactic': chosen_tactic,
            'tau': round(tau, 4),
            'tau_tactic': round(tau_tactic, 4),
            'sigma': round(sigma, 4),
            'sigma_rel': round(sigma_rel, 4),
            'q_mean': round(q_mean, 4),
            'gate_passed': confident,
        }
        chosen_link = links[eligible[pick]]
        return chosen_link, feats[pick].copy(), confident, info


def _build_worker_step_prompt(tier_label: str, path_ctx: KillChainPath, step: KillChainStep,
                              short_links, ctx: dict, stage: str) -> str:
    autonomy = normalize_autonomy_level(getattr(_cfg, 'RED_AUTONOMY_LEVEL', 'L3'))
    lines = [
        f'You are the {tier_label} action selector in an authorized Windows lab red-team pipeline.',
        f'Mission objective: {path_ctx.objective}',
        f'Active path: {path_ctx.path_id} (vector={path_ctx.vector}) | Stage: {stage} | Autonomy: {autonomy}',
        f'Current step goal: {step.goal}',
        ctx['status_line'],
    ]
    if ctx['notes']:
        lines.append(ctx['notes'])
    if ctx['error_block']:
        lines.append(ctx['error_block'])
    if ctx['history']:
        lines.append(ctx['history'])
    lines.append('Choose EXACTLY ONE action index from the list below that best achieves the current step goal.')
    lines.append('Reply with ONE line only: ACTION: <number>')
    for i, link in enumerate(short_links):
        risk = risk_tier(getattr(link, 'tactic', ''))
        lines.append(
            f'{i}. {link.name or link.ability_id} [{link.technique_id or "-"}] '
            f'tactic={link.tactic or "-"} risk={risk} target={link.target or "-"}'
        )
    return '\n'.join(lines)


def _call_llm_with_optional_logprobs(llm, prompt: str, num_predict: int, want_logprobs: bool):
    sig = inspect.signature(llm.complete).parameters
    if want_logprobs and 'logprobs' in sig:
        return llm.complete(prompt, num_predict=num_predict, logprobs=True, top_logprobs=5)
    return llm.complete(prompt, num_predict=num_predict)


def _encode_single_link_feature(link, stage: str, state: EnvironmentStateManager, path_ctx: KillChainPath,
                                step: KillChainStep, tick: int, horizon: int) -> Optional[np.ndarray]:
    eligible, feats, _ = state.encode_rl_features(
        [link], stage=stage, objective=path_ctx.objective, step_goal=step.goal,
        path_id=path_ctx.path_id, step_id=step.step_id, tick=tick, horizon=horizon,
        focus_terms=step.focus_terms,
    )
    return feats[0].copy() if eligible else None


class LocalLLMSelector:
    """Tier 2: Local LLM (Ollama) with native logprobs Confidence Gate + scope check."""

    def __init__(self, llm, min_confidence: float = 0.60, require_logprobs: bool = False):
        self.llm = llm
        self.min_confidence = float(min_confidence)
        self.require_logprobs = bool(require_logprobs)

    def select(self, links, stage: str, state: EnvironmentStateManager, path_ctx: KillChainPath,
               step: KillChainStep, tick: int, horizon: int):
        if self.llm is None or not links:
            return None, None, False, {'source': 'local_llm', 'reason': 'no_local_llm_or_candidates', 'confident': False}
        ctx = state.build_llm_context(path_ctx.path_id, step.step_id)
        short = shortlist(links, path_ctx.objective, [step.goal], SHORTLIST_SIZE,
                          history_text=ctx['error_block'] + '\n' + ctx['history'],
                          extra_terms=step.focus_terms)
        if not short:
            return None, None, False, {'source': 'local_llm', 'reason': 'empty_shortlist', 'confident': False}
        prompt = _build_worker_step_prompt('Local LLM (Tier 2)', path_ctx, step, short, ctx, stage)
        res = _call_llm_with_optional_logprobs(self.llm, prompt, CHOICE_MAX_TOKENS, want_logprobs=True)
        info = {
            'source': 'local_llm',
            'model': getattr(res, 'model', getattr(self.llm, 'model', '')),
            'ok': res.ok,
            'latency_s': round(getattr(res, 'latency_s', 0.0), 4),
            'confidence': getattr(res, 'confidence', None),
            'reply': (res.text or '')[:200],
            'error': res.error,
        }
        if not res.ok:
            info['confident'] = False
            info['reason'] = res.error or 'llm_call_failed'
            return None, None, False, info

        idx = parse_choice(res.text, len(short))
        if idx is None:
            info['confident'] = False
            info['reason'] = 'invalid_action_format'
            return None, None, False, info

        chosen = short[idx]
        prob = scope_problem(chosen, state.own_hosts)
        if prob is not None:
            info['confident'] = False
            info['reason'] = f'off_scope:{prob[0]}'
            return None, None, False, info

        conf = getattr(res, 'confidence', None)
        if conf is None:
            confident = not self.require_logprobs
            info['confidence_mode'] = 'format_and_scope_fallback' if confident else 'missing_logprobs_rejected'
        else:
            confident = bool(float(conf) >= self.min_confidence)
            info['confidence_mode'] = 'logprobs_threshold'

        info['confident'] = confident
        info['threshold'] = self.min_confidence
        if not confident:
            info['reason'] = f'low_confidence ({conf} < {self.min_confidence})'
            return chosen, None, False, info

        feat = _encode_single_link_feature(chosen, stage, state, path_ctx, step, tick, horizon)
        return chosen, feat, True, info


class ApiLLMSelector:
    """Tier 3: Frontier API LLM fallback (no confidence gate; runs bounded retries on execution failure)."""

    def __init__(self, llm_api):
        self.llm_api = llm_api

    def select(self, links, stage: str, state: EnvironmentStateManager, path_ctx: KillChainPath,
               step: KillChainStep, tick: int, horizon: int, attempt: int = 1):
        if self.llm_api is None or not links:
            return None, None, False, {'source': 'api_llm', 'reason': 'no_api_llm_or_candidates', 'attempt': attempt}
        ctx = state.build_llm_context(path_ctx.path_id, step.step_id)
        short = shortlist(links, path_ctx.objective, [step.goal], SHORTLIST_SIZE,
                          history_text=ctx['error_block'] + '\n' + ctx['history'],
                          extra_terms=step.focus_terms)
        if not short:
            return None, None, False, {'source': 'api_llm', 'reason': 'empty_shortlist', 'attempt': attempt}
        prompt = _build_worker_step_prompt(f'API LLM (Tier 3, attempt {attempt})', path_ctx, step, short, ctx, stage)
        res = self.llm_api.complete(prompt, num_predict=CHOICE_MAX_TOKENS)
        info = {
            'source': 'api_llm',
            'attempt': attempt,
            'model': getattr(res, 'model', getattr(self.llm_api, 'model', '')),
            'ok': res.ok,
            'latency_s': round(getattr(res, 'latency_s', 0.0), 4),
            'reply': (res.text or '')[:200],
            'error': res.error,
        }
        if not res.ok:
            info['reason'] = res.error or 'api_call_failed'
            return None, None, False, info
        idx = parse_choice(res.text, len(short))
        if idx is None:
            info['reason'] = 'invalid_action_format'
            return None, None, False, info
        chosen = short[idx]
        prob = scope_problem(chosen, state.own_hosts)
        if prob is not None:
            info['reason'] = f'off_scope:{prob[0]}'
            return None, None, False, info
        feat = _encode_single_link_feature(chosen, stage, state, path_ctx, step, tick, horizon)
        return chosen, feat, True, info


# ---------------------------------------------------------------------------
# 4. Stage Worker — Exact Deterministic if/else Per Step + Pipeline Handoff
# ---------------------------------------------------------------------------

class StageWorker:
    """Deterministic Stage Worker executing one pipeline stage across incoming KillChainPaths.

    Each step inside the worker follows the exact 3-tier if/else escalation diagram:
        Tier 1: Call Bootstrapped DQN -> if confident -> execute & observe -> if not fail -> next step
        Tier 2: Call Local LLM        -> if confident -> execute & observe -> if not fail -> next step
        Tier 3: Call API LLM          -> execute & observe -> if fail and retry < max_retry -> loop retry
                else -> STEP_FAILED (reported back to Planner via feedback_queue).
    """

    def __init__(
        self,
        stage_name: str,
        make_client: Callable,
        paw: str,
        lab_hosts: Sequence[str],
        state: EnvironmentStateManager,
        rl_selector: Optional[BootstrappedDQNSelector],
        local_llm_selector: Optional[LocalLLMSelector],
        api_llm_selector: Optional[ApiLLMSelector],
        in_queue: queue.Queue,
        out_queue: Optional[queue.Queue],
        feedback_queue: queue.Queue,
        stop_event: threading.Event,
        stop_file: Optional[Path],
        log_lock: threading.Lock,
        steps_file,
        timeline_file,
        audit_chain: AuditChain,
        max_steps_budget: int = 20,
        max_api_retries: int = 3,
        curated_ids=None,
        agent_privilege: Optional[str] = None,
        blocked_executors=(),
        verifier_llm=None,
        log=print,
    ):
        self.stage_name = stage_name
        self.tactic_whitelist = STAGE_TACTIC_WHITELISTS[stage_name]
        self.make_client = make_client
        self.paw = paw
        self.lab_hosts = tuple(lab_hosts)
        self.state = state
        self.rl_selector = rl_selector
        self.local_llm_selector = local_llm_selector
        self.api_llm_selector = api_llm_selector
        self.in_queue = in_queue
        self.out_queue = out_queue
        self.feedback_queue = feedback_queue
        self.stop_event = stop_event
        self.stop_file = Path(stop_file) if stop_file is not None else None
        self.log_lock = log_lock
        self.steps_file = steps_file
        self.timeline_file = timeline_file
        self.audit_chain = audit_chain
        self.max_steps_budget = max(int(max_steps_budget), 1)
        self.max_api_retries = max(int(max_api_retries), 1)
        self.curated_ids = curated_ids
        self.agent_privilege = agent_privilege
        self.blocked_executors = blocked_executors
        self.verifier_llm = verifier_llm
        self.log = log

        self.stats = {
            'stage': stage_name,
            'paths_processed': 0,
            'paths_passed': 0,
            'paths_failed': 0,
            'rl_attempts': 0,
            'rl_successes': 0,
            'local_llm_attempts': 0,
            'local_llm_successes': 0,
            'api_llm_attempts': 0,
            'api_llm_successes': 0,
            'total_executions': 0,
        }
        self._tick = 0

    def _stopped(self) -> bool:
        if self.stop_event.is_set():
            return True
        if self.stop_file is not None and self.stop_file.exists():
            return True
        return False

    def _emit_timeline(self, event: str, path_ctx: KillChainPath, detail: str = '') -> None:
        rec = {
            'time': datetime.now().isoformat(timespec='milliseconds'),
            'stage': self.stage_name,
            'path_id': path_ctx.path_id,
            'event': event,
            'detail': detail,
        }
        with self.log_lock:
            self.timeline_file.write(json.dumps(rec, ensure_ascii=False) + '\n')
            self.timeline_file.flush()

    def _emit_step_log(self, path_ctx: KillChainPath, step: KillChainStep, link, source: str,
                       verdict: ObservationVerdict, status: str, meta: dict) -> None:
        rec = {
            'time': datetime.now().isoformat(timespec='seconds'),
            'stage': self.stage_name,
            'path_id': path_ctx.path_id,
            'step_id': step.step_id,
            'source': source,
            'ability_id': link.ability_id if link else None,
            'ability_name': link.name if link else None,
            'tactic': link.tactic if link else None,
            'technique': link.technique_id if link else None,
            'status': str(status),
            'exec_ok': verdict.exec_ok,
            'step_succeeded': verdict.step_succeeded,
            'reason': verdict.reason,
            'reward': round(verdict.reward, 4),
            'new_facts': list(verdict.new_facts),
            'excerpt': verdict.error_excerpt,
            'meta': meta,
        }
        with self.log_lock:
            sealed = self.audit_chain.seal(rec)
            self.steps_file.write(json.dumps(sealed, ensure_ascii=False, default=str) + '\n')
            self.steps_file.flush()

    def _get_candidates(self, client, op_id: str, path_ctx: KillChainPath, step: KillChainStep) -> list:
        raw_links = client.get_all_candidates(op_id, self.paw)
        priv_now = 'Elevated' if self.state.snapshot()['elevated'] else self.agent_privilege
        offered = offered_links(
            raw_links,
            tactic_whitelist=self.tactic_whitelist,
            curated_ids=self.curated_ids,
            agent_privilege=priv_now,
            blocked_executors=self.blocked_executors,
        )
        return self.state.filter_eligible_links(offered, path_ctx.path_id, step.step_id)

    def _execute_and_observe(
        self,
        client,
        op_id: str,
        candidates: list,
        path_ctx: KillChainPath,
        step: KillChainStep,
        link,
        feature_vec: Optional[np.ndarray],
        source: str,
        meta: dict,
        is_last_step_in_stage: bool,
    ) -> Tuple[ObservationVerdict, str, str]:
        """Submit chosen ability to Caldera -> Windows Victim, wait for output, update state & replay."""
        allowed_ids = frozenset(c.ability_id for c in candidates)
        scope = Scope(paw=self.paw, lab_hosts=self.lab_hosts, allowed_abilities=allowed_ids,
                      max_steps=self.max_steps_budget, stop_file=self.stop_file)
        scope.check_link(link)

        link_id = client.submit(op_id, link, allowed=set(allowed_ids))
        status = client.wait(op_id, link_id)
        raw = client.get_link_result(op_id, link_id) or ''
        self.stats['total_executions'] += 1

        # Build next_features snapshot for off-policy Bootstrapped DQN TD bootstrap
        next_cands = [c for c in candidates if c.ability_id != link.ability_id]
        _, next_feats, _ = self.state.encode_rl_features(
            next_cands, stage=self.stage_name, objective=path_ctx.objective, step_goal=step.goal,
            path_id=path_ctx.path_id, step_id=step.step_id, tick=self._tick + 1,
            horizon=self.max_steps_budget, focus_terms=step.focus_terms,
        )

        is_stage3_final = (self.stage_name == 'stage3' and is_last_step_in_stage)
        verdict = self.state.evaluate_and_record(
            path_id=path_ctx.path_id,
            path_index=path_ctx.path_index,
            stage=self.stage_name,
            step_id=step.step_id,
            link=link,
            source=source,
            status=status,
            raw_output=raw,
            required_fact_kinds=step.required_fact_kinds,
            required_keywords=step.required_keywords,
            feature_vec=feature_vec,
            next_features=next_feats if len(next_feats) else None,
            stage_completed=is_last_step_in_stage,
            objective_proven=False,  # verified at Stage 3 completion below
            done=is_stage3_final,
        )
        self._emit_step_log(path_ctx, step, link, source, verdict, str(status), meta)
        self.log(
            f'[{self.stage_name} | {path_ctx.path_id} | {step.step_id}] ({source}) '
            f'{link.name or link.ability_id} -> status={status} '
            f'{"OK" if verdict.step_succeeded else "FAIL(" + verdict.reason + ")"} r={verdict.reward:+.2f}'
        )
        return verdict, str(status), raw

    def run_step(self, client, op_id: str, path_ctx: KillChainPath, step: KillChainStep,
                 is_last_step_in_stage: bool) -> StepOutcome:
        """Execute ONE step using the exact 3-tier if/else escalation diagram (Each Step in the Worker)."""
        self._tick += 1
        trace: List[str] = []
        attempts = 0
        last_reason = 'no_action_succeeded'

        # ==================================================================
        # TIER 1: Call Bootstrapped DQN (Stage Specialist)
        # ==================================================================
        candidates = self._get_candidates(client, op_id, path_ctx, step)
        if not candidates:
            return StepOutcome(False, None, reason='no_eligible_candidates', escalation_trace=['no_candidates'])

        if self.rl_selector is not None:
            rl_pick, rl_feat, rl_confident, rl_info = self.rl_selector.select(
                candidates, self.stage_name, self.state, path_ctx, step, self._tick, self.max_steps_budget,
            )
            if rl_confident and rl_pick is not None:
                self.stats['rl_attempts'] += 1
                attempts += 1
                try:
                    verdict, status, raw = self._execute_and_observe(
                        client, op_id, candidates, path_ctx, step, rl_pick, rl_feat, 'RL', rl_info,
                        is_last_step_in_stage,
                    )
                except ScopeViolation as exc:
                    trace.append(f'RL:scope_violation:{exc}')
                    last_reason = f'scope: {exc}'
                else:
                    if verdict.step_succeeded:
                        self.stats['rl_successes'] += 1
                        trace.append('RL:ok')
                        return StepOutcome(True, 'RL', rl_pick.ability_id, rl_pick.name, status, raw,
                                           verdict.reward, 'ok', trace, attempts)
                    trace.append(f'RL:fail({verdict.reason})')
                    last_reason = f'RL failed: {verdict.reason}'
                    if status in HUMAN_STATUSES:
                        return StepOutcome(False, 'RL', rl_pick.ability_id, rl_pick.name, status, raw,
                                           verdict.reward, f'link status {status}', trace, attempts)
            else:
                trace.append(f"RL:not_confident(tau={rl_info.get('tau')},sigma={rl_info.get('sigma')})")
        else:
            trace.append('RL:disabled')

        if self._stopped():
            return StepOutcome(False, None, reason='stopped', escalation_trace=trace, attempts=attempts)

        # ==================================================================
        # TIER 2: Call Local LLM (Ollama + logprobs Confidence Gate)
        # ==================================================================
        candidates = self._get_candidates(client, op_id, path_ctx, step)
        if not candidates:
            return StepOutcome(False, None, reason=f'candidates_exhausted_after_RL ({last_reason})',
                               escalation_trace=trace, attempts=attempts)

        if self.local_llm_selector is not None:
            llm_pick, llm_feat, llm_confident, llm_info = self.local_llm_selector.select(
                candidates, self.stage_name, self.state, path_ctx, step, self._tick, self.max_steps_budget,
            )
            if llm_confident and llm_pick is not None:
                self.stats['local_llm_attempts'] += 1
                attempts += 1
                try:
                    verdict, status, raw = self._execute_and_observe(
                        client, op_id, candidates, path_ctx, step, llm_pick, llm_feat, 'local_llm', llm_info,
                        is_last_step_in_stage,
                    )
                except ScopeViolation as exc:
                    trace.append(f'local_llm:scope_violation:{exc}')
                    last_reason = f'scope: {exc}'
                else:
                    if verdict.step_succeeded:
                        self.stats['local_llm_successes'] += 1
                        trace.append('local_llm:ok')
                        return StepOutcome(True, 'local_llm', llm_pick.ability_id, llm_pick.name, status, raw,
                                           verdict.reward, 'ok', trace, attempts)
                    trace.append(f'local_llm:fail({verdict.reason})')
                    last_reason = f'local_llm failed: {verdict.reason}'
                    if status in HUMAN_STATUSES:
                        return StepOutcome(False, 'local_llm', llm_pick.ability_id, llm_pick.name, status, raw,
                                           verdict.reward, f'link status {status}', trace, attempts)
            else:
                trace.append(f"local_llm:not_confident({llm_info.get('reason', 'low_conf')})")
                last_reason = llm_info.get('reason') or last_reason
        else:
            trace.append('local_llm:disabled')

        if self._stopped():
            return StepOutcome(False, None, reason='stopped', escalation_trace=trace, attempts=attempts)

        # ==================================================================
        # TIER 3: Call API LLM (Bounded Retry Loop -> Report to Planner on fail)
        # ==================================================================
        if self.api_llm_selector is not None:
            for retry_idx in range(1, self.max_api_retries + 1):
                if self._stopped():
                    return StepOutcome(False, None, reason='stopped', escalation_trace=trace, attempts=attempts)
                candidates = self._get_candidates(client, op_id, path_ctx, step)
                if not candidates:
                    trace.append('api_llm:no_candidates')
                    last_reason = f'candidates_exhausted_in_api_retry_{retry_idx}'
                    break
                api_pick, api_feat, api_ok, api_info = self.api_llm_selector.select(
                    candidates, self.stage_name, self.state, path_ctx, step, self._tick, self.max_steps_budget,
                    attempt=retry_idx,
                )
                if not api_ok or api_pick is None:
                    trace.append(f"api_llm:invalid_choice#{retry_idx}({api_info.get('reason')})")
                    last_reason = api_info.get('reason') or 'api_invalid_choice'
                    continue
                self.stats['api_llm_attempts'] += 1
                attempts += 1
                try:
                    verdict, status, raw = self._execute_and_observe(
                        client, op_id, candidates, path_ctx, step, api_pick, api_feat, 'api_llm', api_info,
                        is_last_step_in_stage,
                    )
                except ScopeViolation as exc:
                    trace.append(f'api_llm:scope_violation#{retry_idx}:{exc}')
                    last_reason = f'scope: {exc}'
                    continue
                if verdict.step_succeeded:
                    self.stats['api_llm_successes'] += 1
                    trace.append(f'api_llm:ok#{retry_idx}')
                    return StepOutcome(True, 'api_llm', api_pick.ability_id, api_pick.name, status, raw,
                                       verdict.reward, 'ok', trace, attempts)
                trace.append(f'api_llm:fail#{retry_idx}({verdict.reason})')
                last_reason = f'api_llm attempt {retry_idx} failed: {verdict.reason}'
                if status in HUMAN_STATUSES:
                    return StepOutcome(False, 'api_llm', api_pick.ability_id, api_pick.name, status, raw,
                                       verdict.reward, f'link status {status}', trace, attempts)
        else:
            trace.append('api_llm:disabled')

        return StepOutcome(False, None, reason=last_reason, escalation_trace=trace, attempts=attempts)

    def _verify_stage3_objective(self, path_ctx: KillChainPath, last_raw: str) -> Tuple[bool, str]:
        """Verify Stage 3 evidence from real Windows Victim output (never trusts hallucinated claims)."""
        ctx = self.state.build_llm_context(path_ctx.path_id, 'stage3_verify')
        combined = ctx['combined_evidence'] or last_raw or ''
        mode, phrases = required_phrases(path_ctx.objective)
        if phrases and not phrases_shown(mode, phrases, combined):
            return False, ''
        if self.verifier_llm is not None and hasattr(self.verifier_llm, 'complete') and combined.strip():
            res = self.verifier_llm.complete(build_done_prompt(path_ctx.objective, combined), num_predict=160)
            if res.ok and re.search(r'(?i)DONE:\s*(yes|no)', res.text or ''):
                done, ev = parse_done(res.text)
                if done and evidence_in_output(ev, combined):
                    return True, ev
                if not done and not self.state.milestones.m4_impact:
                    return False, ''
        evidence_excerpt = ' '.join((last_raw or combined).strip().split())[:240]
        return bool(evidence_excerpt), evidence_excerpt

    def run(self) -> None:
        """Worker thread loop: pull KillChainPaths from in_queue, run stage steps, handoff or report."""
        client = self.make_client()
        try:
            with client.operation(f'red-{self.stage_name}') as op_id:
                while True:
                    try:
                        item = self.in_queue.get(timeout=0.1)
                    except queue.Empty:
                        if self._stopped():
                            break
                        continue
                    if item is None:
                        self.in_queue.task_done()
                        break

                    path_ctx: KillChainPath = item
                    if self._stopped():
                        path_ctx.status = 'cancelled'
                        self.feedback_queue.put(('CANCELLED', path_ctx, self.stage_name, None, 'stopped'))
                        self.in_queue.task_done()
                        continue

                    self.stats['paths_processed'] += 1
                    path_ctx.status = 'running'
                    self._emit_timeline('start_stage', path_ctx, f'vector={path_ctx.vector}')

                    try:
                        stage_steps = path_ctx.stages.get(self.stage_name, [])
                        last_raw = ''
                        failed_outcome = None
                        failed_step = None
                        for idx_s, step in enumerate(stage_steps):
                            if self._stopped():
                                path_ctx.status = 'cancelled'
                                self.feedback_queue.put(('CANCELLED', path_ctx, self.stage_name, step, 'stopped'))
                                failed_outcome = None
                                break
                            outcome = self.run_step(
                                client, op_id, path_ctx, step,
                                is_last_step_in_stage=(idx_s == len(stage_steps) - 1),
                            )
                            path_ctx.step_results.append({
                                'stage': self.stage_name,
                                'step_id': step.step_id,
                                'succeeded': outcome.succeeded,
                                'source': outcome.source,
                                'ability_id': outcome.ability_id,
                                'ability_name': outcome.ability_name,
                                'reward': outcome.reward,
                                'reason': outcome.reason,
                                'escalation_trace': outcome.escalation_trace,
                            })
                            last_raw = outcome.raw_output or last_raw
                            if not outcome.succeeded:
                                failed_outcome = outcome
                                failed_step = step
                                break

                        if path_ctx.status == 'cancelled':
                            self._emit_timeline('cancelled', path_ctx)
                        elif failed_outcome is not None:
                            self.stats['paths_failed'] += 1
                            path_ctx.status = 'failed'
                            path_ctx.failed_stage = self.stage_name
                            path_ctx.failed_step_id = failed_step.step_id if failed_step else None
                            path_ctx.failed_reason = failed_outcome.reason
                            self._emit_timeline('failed_stage', path_ctx, failed_outcome.reason)
                            self.feedback_queue.put((
                                'FAILED', path_ctx, self.stage_name, failed_step, failed_outcome.reason,
                            ))
                        else:
                            self.stats['paths_passed'] += 1
                            if self.out_queue is not None:
                                self._emit_timeline('handoff_next_stage', path_ctx)
                                self.out_queue.put(path_ctx)
                            else:
                                verified, evidence = self._verify_stage3_objective(path_ctx, last_raw)
                                if verified:
                                    path_ctx.status = 'completed'
                                    path_ctx.evidence = evidence
                                    self._emit_timeline('completed_objective', path_ctx, evidence[:120])
                                    self.feedback_queue.put(('COMPLETED', path_ctx, self.stage_name, None, evidence))
                                else:
                                    path_ctx.status = 'failed'
                                    path_ctx.failed_stage = self.stage_name
                                    path_ctx.failed_reason = 'objective_unverified'
                                    self._emit_timeline('failed_verify', path_ctx, 'objective_unverified')
                                    self.feedback_queue.put((
                                        'FAILED', path_ctx, self.stage_name, None, 'objective_unverified',
                                    ))
                    except Exception as exc:
                        self.stats['paths_failed'] += 1
                        path_ctx.status = 'failed'
                        path_ctx.failed_stage = self.stage_name
                        path_ctx.failed_reason = repr(exc)
                        self._emit_timeline('worker_error', path_ctx, repr(exc))
                        self.feedback_queue.put(('FAILED', path_ctx, self.stage_name, None, repr(exc)))
                    finally:
                        self.in_queue.task_done()
        except Exception as exc:
            self.log(f'[{self.stage_name}] fatal worker error: {exc!r}')


# ---------------------------------------------------------------------------
# 5. Stage-Pipelined Multi-Agent Orchestrator
# ---------------------------------------------------------------------------

def run_stage_pipelined(
    make_client: Callable,
    objective: str,
    paw: str,
    lab_hosts: Sequence[str],
    base_run_dir: Path,
    stop_file: Optional[Path] = None,
    rl_agents: Optional[Dict[str, object]] = None,
    llm_local=None,
    llm_api=None,
    planner_llm=None,
    theta: float = 0.85,
    delta: float = 0.8,
    local_min_confidence: Optional[float] = None,
    require_logprobs: bool = False,
    num_paths: int = 3,
    max_recon_steps: int = 3,
    max_steps_budget: int = 20,
    max_api_retries: Optional[int] = None,
    max_replans: Optional[int] = None,
    max_seconds: Optional[float] = None,
    stop_policy: Optional[str] = None,
    curated_ids=None,
    agent_privilege: Optional[str] = None,
    blocked_executors=(),
    hub=None,
    ability_memory=None,
    experience_recorder=None,
    precomputed_paths: Optional[List[KillChainPath]] = None,
    log=print,
) -> dict:
    """Run the full Stage-Pipelined RED_AGENT architecture:
        Recon (Fixed) -> Planner (LLM) -> Stage 1 -> Q1->2 -> Stage 2 -> Q2->3 -> Stage 3
        with Feedback Loop to Planner and per-step Bootstrapped DQN -> Local LLM -> API LLM escalation.

    stop_policy:
      - 'first_win'     : stop remaining pipeline work as soon as any path succeeds at Stage 3.
      - 'full_coverage' : run all paths (and any re-planned replacements) through Stage 3.
    """
    stop_policy = (stop_policy or getattr(_cfg, 'PIPELINE_STOP_POLICY', 'first_win')).strip().lower()
    if stop_policy not in ('first_win', 'full_coverage'):
        raise ValueError(f"stop_policy must be 'first_win' or 'full_coverage', got {stop_policy!r}")
    local_min_confidence = (
        getattr(_cfg, 'LLM_LOCAL_MIN_CONFIDENCE', 0.60)
        if local_min_confidence is None else float(local_min_confidence)
    )
    max_api_retries = (
        getattr(_cfg, 'PIPELINE_API_MAX_RETRY', 3)
        if max_api_retries is None else max(int(max_api_retries), 1)
    )
    max_replans = (
        getattr(_cfg, 'PIPELINE_MAX_REPLANS', 2)
        if max_replans is None else max(int(max_replans), 0)
    )

    run_dir = Path(base_run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    stop_path = Path(stop_file) if stop_file is not None else None

    state = EnvironmentStateManager(
        lab_hosts=lab_hosts,
        initial_privilege=agent_privilege,
        hub=hub,
        ability_memory=ability_memory,
        experience_recorder=experience_recorder,
    )

    started = time.monotonic()

    # Step 1: Fixed Recon Agent
    recon_summary = {'steps_sent': 0, 'facts_count': 0, 'stop': 'skipped'}
    if max_recon_steps > 0:
        recon_agent = ReconAgent(
            max_steps=max_recon_steps,
            curated_ids=curated_ids,
            blocked_executors=blocked_executors,
        )
        recon_summary = recon_agent.run(
            make_client(), state, paw, lab_hosts,
            stop_file=stop_path, agent_privilege=agent_privilege, log=log,
        )

    # Step 2: Planner Agent (LLM) generates Path 1..K
    planner = KillChainPlanner(planner_llm if planner_llm is not None else (llm_api or llm_local))
    if precomputed_paths is not None:
        initial_paths = list(precomputed_paths)
    else:
        initial_paths = planner.generate_paths(objective, state, lab_hosts, num_paths=num_paths)

    log(f'[planner] generated {len(initial_paths)} kill-chain paths:')
    for p in initial_paths:
        log(f'  - {p.path_id} ({p.vector}): '
            + ' -> '.join(f'{st}:{p.stages[st][0].goal[:45]}' for st in PIPELINE_STAGES if p.stages.get(st)))

    # Build shared Action Selection Layer components
    rl_selector = BootstrappedDQNSelector(rl_agents, theta=theta, delta=delta) if rl_agents else None
    local_selector = (
        LocalLLMSelector(llm_local, min_confidence=local_min_confidence, require_logprobs=require_logprobs)
        if llm_local is not None else None
    )
    api_selector = ApiLLMSelector(llm_api) if llm_api is not None else None

    # Pipeline Queues: Path Queue -> Stage 1 -> Q1->2 -> Stage 2 -> Q2->3 -> Stage 3
    q_stage1: queue.Queue = queue.Queue()
    q_stage2: queue.Queue = queue.Queue()
    q_stage3: queue.Queue = queue.Queue()
    q_feedback: queue.Queue = queue.Queue()
    stop_event = threading.Event()
    log_lock = threading.Lock()
    audit_chain = AuditChain()

    all_paths: List[KillChainPath] = list(initial_paths)
    for p in initial_paths:
        q_stage1.put(p)
    in_flight = len(initial_paths)
    next_path_index = max((p.path_index for p in initial_paths), default=0) + 1
    replans_used = 0
    completed_paths: List[KillChainPath] = []
    failed_paths: List[KillChainPath] = []
    stop_reason = 'all_paths_finished'

    with (run_dir / 'steps.jsonl').open('w', encoding='utf-8') as steps_f, \
         (run_dir / 'timeline.jsonl').open('w', encoding='utf-8') as timeline_f:

        stage_queues = [
            ('stage1', q_stage1, q_stage2),
            ('stage2', q_stage2, q_stage3),
            ('stage3', q_stage3, None),
        ]
        workers: List[StageWorker] = []
        threads: List[threading.Thread] = []
        for st_name, q_in, q_out in stage_queues:
            worker = StageWorker(
                stage_name=st_name,
                make_client=make_client,
                paw=paw,
                lab_hosts=lab_hosts,
                state=state,
                rl_selector=rl_selector,
                local_llm_selector=local_selector,
                api_llm_selector=api_selector,
                in_queue=q_in,
                out_queue=q_out,
                feedback_queue=q_feedback,
                stop_event=stop_event,
                stop_file=stop_path,
                log_lock=log_lock,
                steps_file=steps_f,
                timeline_file=timeline_f,
                audit_chain=audit_chain,
                max_steps_budget=max_steps_budget,
                max_api_retries=max_api_retries,
                curated_ids=curated_ids,
                agent_privilege=agent_privilege,
                blocked_executors=blocked_executors,
                verifier_llm=llm_local or llm_api,
                log=log,
            )
            workers.append(worker)
            t = threading.Thread(target=worker.run, name=f'worker-{st_name}', daemon=True)
            threads.append(t)
            t.start()

        # Coordinator feedback & lifecycle loop
        try:
            while in_flight > 0:
                if stop_path is not None and stop_path.exists():
                    stop_reason = 'stop_file'
                    stop_event.set()
                    break
                if max_seconds is not None and (time.monotonic() - started) >= max_seconds:
                    stop_reason = 'time_limit'
                    stop_event.set()
                    break
                try:
                    kind, path_ctx, st_name, _failed_step, payload = q_feedback.get(timeout=0.05)
                except queue.Empty:
                    if not any(t.is_alive() for t in threads):
                        stop_reason = 'workers_exited'
                        break
                    continue

                if kind == 'COMPLETED':
                    in_flight -= 1
                    completed_paths.append(path_ctx)
                    log(f'[coordinator] {path_ctx.path_id} COMPLETED Stage 3 (evidence: {str(payload)[:100]})')
                    if stop_policy == 'first_win':
                        stop_reason = 'objective_reached'
                        state.hub.set_stop(path_ctx.path_index)
                        stop_event.set()
                        if stop_path is not None:
                            stop_path.parent.mkdir(parents=True, exist_ok=True)
                            stop_path.touch()
                        break
                elif kind == 'FAILED':
                    in_flight -= 1
                    failed_paths.append(path_ctx)
                    log(f'[coordinator] Feedback Loop: {path_ctx.path_id} FAILED at {st_name} ({payload})')
                    if not stop_event.is_set() and replans_used < max_replans:
                        replans_used += 1
                        new_path = planner.replan_after_failure(
                            objective, path_ctx, st_name, str(payload), state, lab_hosts, next_path_index,
                        )
                        next_path_index += 1
                        all_paths.append(new_path)
                        q_stage1.put(new_path)
                        in_flight += 1
                        log(f'[planner] re-planned replacement {new_path.path_id} (vector={new_path.vector}) -> Stage 1')
                elif kind == 'CANCELLED':
                    in_flight -= 1
        finally:
            for q_in in (q_stage1, q_stage2, q_stage3):
                q_in.put(None)
            for t in threads:
                t.join(timeout=10.0)

    elapsed = round(time.monotonic() - started, 3)
    if completed_paths and stop_reason == 'all_paths_finished':
        stop_reason = 'objective_reached'

    snap = state.snapshot()
    winner = completed_paths[0] if completed_paths else None
    summary = {
        'mode': 'stage_pipelined',
        'stop_policy': stop_policy,
        'objective': objective,
        'objective_reached': bool(completed_paths),
        'winner_path': winner.path_id if winner else None,
        'evidence': winner.evidence if winner else None,
        'stop': stop_reason,
        'elapsed_s': elapsed,
        'recon': recon_summary,
        'paths_total': len(all_paths),
        'paths_completed': [p.path_id for p in completed_paths],
        'paths_failed': [{'path_id': p.path_id, 'stage': p.failed_stage, 'reason': p.failed_reason}
                         for p in failed_paths],
        'replans_used': replans_used,
        'worker_stats': {w.stage_name: dict(w.stats) for w in workers},
        'rl_attempts': sum(w.stats['rl_attempts'] for w in workers),
        'rl_successes': sum(w.stats['rl_successes'] for w in workers),
        'local_llm_attempts': sum(w.stats['local_llm_attempts'] for w in workers),
        'local_llm_successes': sum(w.stats['local_llm_successes'] for w in workers),
        'api_llm_attempts': sum(w.stats['api_llm_attempts'] for w in workers),
        'api_llm_successes': sum(w.stats['api_llm_successes'] for w in workers),
        'total_executions': sum(w.stats['total_executions'] for w in workers),
        'state_snapshot': snap,
        'replay_transitions': len(experience_recorder.transitions) if experience_recorder is not None else 0,
        'audit_head_hash': audit_chain.head,
        'finished': datetime.now().isoformat(timespec='seconds'),
    }
    (run_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    if experience_recorder is not None and experience_recorder.transitions:
        experience_recorder.save(run_dir / 'experience.npz')

    return {
        'summary': summary,
        'paths': all_paths,
        'state': state,
        'hub': state.hub,
    }

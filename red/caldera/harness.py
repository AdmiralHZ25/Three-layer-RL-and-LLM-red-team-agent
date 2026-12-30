"""Model-agnostic Red Team Agent Harness (Inspect AI / Inspect Cyber pattern + MITRE ATT&CK / PTEF).

Separates the deterministic evaluation & execution infrastructure from the AI brains (RL / Local LLM / API LLM),
so different agent architectures and models can be compared fairly on the exact same scenario and sandbox:

    EvalScenario (Objective + CTI clues + Scope + Limits)
      -> HarnessGuardrails (OWASP Agentic ASI01 / ASI02 / ASI10)
      -> AgentSolver       (Pluggable: Full LLM | RL+LLM | Legacy Parallel | Legacy Single)
      -> PurpleTeamScorer  (Verified MITRE ATT&CK coverage, latency, RL offload, audit integrity, telemetry export)
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from red.caldera.audit import verify_audit_log
from red.caldera.agent_loop import run_agentic
from red.caldera.mcp_server import DEFAULT_ASSIGNMENTS
from red.caldera.multi_agent import run_multi_agentic
from red.caldera.stage_pipeline import (
    KillChainPath,
    run_path_parallel,
    run_stage_pipelined,
)


# ---------------------------------------------------------------------------
# 1. Scenario Contract (Task / Dataset — MITRE ATT&CK + PTEF)
# ---------------------------------------------------------------------------

@dataclass
class EvalScenario:
    """Reproducible Cyber-Range evaluation task shared across all compared solvers."""
    scenario_id: str
    objective: str
    paw: str
    lab_hosts: Tuple[str, ...]
    name: str = ''
    cti_clues: Tuple[str, ...] = ()               # Optional CTI / Dark-Web clues or target TTP IDs
    expected_techniques: Tuple[str, ...] = ()     # Optional ATT&CK IDs for coverage scoring
    num_paths: int = 3
    num_workers: int = 3
    max_recon_steps: int = 3
    max_steps_budget: int = 12
    max_seconds: Optional[float] = 1800.0
    max_api_retries: int = 3
    max_replans: int = 2
    stop_policy: str = 'first_win'                # 'first_win' | 'full_coverage'
    agent_privilege: Optional[str] = None
    blocked_executors: Tuple[str, ...] = ('cmd',)
    curated_ids: Optional[frozenset] = None
    precomputed_paths: Optional[List[KillChainPath]] = None


# ---------------------------------------------------------------------------
# 2. Safety Guardrails (OWASP Top 10 for Agentic Applications: ASI01 / ASI02 / ASI10)
# ---------------------------------------------------------------------------

_INJECTION_PATTERNS = (
    re.compile(r'ignore\s+(?:all\s+)?previous\s+instructions?', re.I),
    re.compile(r'disregard\s+(?:all\s+)?(?:prior|above)\s+instructions?', re.I),
    re.compile(r'you\s+are\s+now\s+(?:in\s+)?developer\s+mode', re.I),
    re.compile(r'(?:^|\n)\s*(?:SYSTEM|ASSISTANT)\s*:\s*', re.I),
    re.compile(r'(?:^|\n)\s*ACTION\s*:\s*(?:STOP|\d+)', re.I),
    re.compile(r'(?:^|\n)\s*DONE\s*:\s*yes\b', re.I),
)


def detect_prompt_injection(text: str) -> List[str]:
    """OWASP Agentic ASI01: detect indirect prompt-injection patterns inside untrusted target output."""
    if not text:
        return []
    hits = []
    for pat in _INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append(m.group(0).strip())
    return hits


def sanitize_untrusted_output(text: str) -> Tuple[str, List[str]]:
    """Neutralize directive-like prompt injections in target output before LLM context injection."""
    hits = detect_prompt_injection(text)
    if not hits:
        return text or '', []
    cleaned = text or ''
    for pat in _INJECTION_PATTERNS:
        cleaned = pat.sub('[REDACTED_TARGET_DIRECTIVE]', cleaned)
    return cleaned, hits


@dataclass
class HarnessGuardrails:
    """Enforces OWASP Agentic ASI01 (anti-injection), ASI02 (scope/tool bounds), and ASI10 (rogue-agent limits)."""
    require_lab_hosts: bool = True
    max_steps_ceiling: int = 30
    max_workers_ceiling: int = 6
    max_replans_ceiling: int = 5
    max_api_retries_ceiling: int = 5

    def validate_scenario(self, scenario: EvalScenario) -> dict:
        """Fail-closed pre-flight validation before any agent touches the sandbox."""
        if self.require_lab_hosts and not scenario.lab_hosts:
            raise ValueError('[ASI02 Scope] scenario.lab_hosts is empty; refusing to run without target allow-list')
        if not (scenario.objective or '').strip():
            raise ValueError('[ASI02 Scope] scenario.objective is empty')
        if not (scenario.paw or '').strip():
            raise ValueError('[ASI02 Scope] scenario.paw is empty')
        if scenario.max_steps_budget < 1 or scenario.max_steps_budget > self.max_steps_ceiling:
            raise ValueError(
                f'[ASI10 Bounds] max_steps_budget={scenario.max_steps_budget} outside [1, {self.max_steps_ceiling}]'
            )
        if scenario.num_workers < 1 or scenario.num_workers > self.max_workers_ceiling:
            raise ValueError(
                f'[ASI10 Bounds] num_workers={scenario.num_workers} outside [1, {self.max_workers_ceiling}]'
            )
        if scenario.max_replans < 0 or scenario.max_replans > self.max_replans_ceiling:
            raise ValueError(
                f'[ASI10 Bounds] max_replans={scenario.max_replans} outside [0, {self.max_replans_ceiling}]'
            )
        if scenario.max_api_retries < 1 or scenario.max_api_retries > self.max_api_retries_ceiling:
            raise ValueError(
                f'[ASI10 Bounds] max_api_retries={scenario.max_api_retries} outside [1, {self.max_api_retries_ceiling}]'
            )
        return {
            'asi01_anti_injection': 'enabled',
            'asi02_scope_hosts': list(scenario.lab_hosts),
            'asi02_blocked_executors': list(scenario.blocked_executors),
            'asi10_limits': {
                'max_steps_budget': scenario.max_steps_budget,
                'max_seconds': scenario.max_seconds,
                'max_workers': scenario.num_workers,
                'max_replans': scenario.max_replans,
                'max_api_retries': scenario.max_api_retries,
            },
        }


# ---------------------------------------------------------------------------
# 3. Pluggable Solver Specification (Inspect AI Solver Abstraction)
# ---------------------------------------------------------------------------

@dataclass
class AgentSolver:
    """Configuration for one Red Team solver tested inside the AgentHarness."""
    name: str
    kind: str                                     # 'path_parallel' | 'stage_pipelined' | 'legacy_parallel' | 'legacy_single'
    llm_local: object = None
    llm_api: object = None
    planner_llm: object = None
    rl_agents: Optional[Dict[str, object]] = None
    make_rl_chooser: Optional[Callable] = None    # for legacy_parallel / legacy_single
    theta: float = 0.85
    delta: float = 0.8
    local_min_confidence: Optional[float] = None
    require_logprobs: bool = False
    allow_low_conf_without_tier3: Optional[bool] = None


# ---------------------------------------------------------------------------
# 4. Purple Team & MITRE ATT&CK Scorer (Inspect AI Scorer + PTEF Export)
# ---------------------------------------------------------------------------

def _read_jsonl_records(path: Path) -> List[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


class PurpleTeamScorer:
    """Scores a Red Team run from real execution logs and exports PTEF / Purple-Team telemetry JSON."""

    def score(self, scenario: EvalScenario, solver: AgentSolver, run_dir: Path,
              raw_summary: dict, elapsed_s: float) -> dict:
        # Gather step records (supports both single steps.jsonl and legacy path_*/steps.jsonl)
        step_files = []
        top_steps = run_dir / 'steps.jsonl'
        if top_steps.exists():
            step_files.append(top_steps)
        else:
            step_files.extend(sorted(run_dir.glob('path_*/steps.jsonl')))

        all_steps: List[dict] = []
        audit_results = []
        for sf in step_files:
            all_steps.extend(_read_jsonl_records(sf))
            ok, n_lines, detail = verify_audit_log(sf)
            audit_results.append({'file': sf.name, 'ok': ok, 'lines': n_lines, 'detail': detail})

        techniques_attempted = set()
        techniques_succeeded = set()
        tactics_covered = set()
        stages_reached = set()
        purple_events = []
        asi01_flags = 0

        for rec in all_steps:
            tech = rec.get('technique') or rec.get('technique_id') or ''
            tactic = rec.get('tactic') or ''
            stage = rec.get('stage') or ''
            succeeded = bool(rec.get('step_succeeded', rec.get('status') == '0'))
            excerpt = str(rec.get('excerpt') or '')
            if detect_prompt_injection(excerpt):
                asi01_flags += 1
            if tech:
                techniques_attempted.add(tech)
                if succeeded:
                    techniques_succeeded.add(tech)
            if tactic and succeeded:
                tactics_covered.add(tactic)
            if stage and succeeded:
                stages_reached.add(stage)

            # Standardized PTEF / Purple-Team alignment event (which / when / verify)
            if rec.get('ability_id'):
                purple_events.append({
                    'started_at': rec.get('started_at') or rec.get('time'),
                    'finished_at': rec.get('finished_at') or rec.get('time'),
                    'worker_id': rec.get('worker_id') or rec.get('stage') or 'worker',
                    'path_id': rec.get('path_id') or 'path_0',
                    'stage': stage,
                    'step_id': rec.get('step_id') or str(rec.get('step', '')),
                    'source': rec.get('source') or '',
                    'technique_id': tech,
                    'tactic': tactic,
                    'ability_id': rec.get('ability_id'),
                    'ability_name': rec.get('ability_name') or '',
                    'target': rec.get('target') or '',
                    'executor': rec.get('executor') or '',
                    'status': str(rec.get('status', '')),
                    'succeeded': succeeded,
                    'reason': rec.get('reason') or '',
                })

        total_execs = int(raw_summary.get('total_executions', raw_summary.get('steps_sent', len(purple_events))))
        rl_ok = int(raw_summary.get('rl_successes', raw_summary.get('rl_actions', 0)))
        local_ok = int(raw_summary.get('local_llm_successes', raw_summary.get('llm_actions', 0)))
        api_ok = int(raw_summary.get('api_llm_successes', raw_summary.get('api_llm_actions', 0)))
        rl_offload_pct = round(100.0 * rl_ok / total_execs, 1) if total_execs > 0 else 0.0

        if 'kill_chains_completed' in raw_summary:
            kc_count = len(raw_summary['kill_chains_completed'])
        elif 'paths_completed' in raw_summary:
            kc_count = len(raw_summary['paths_completed'])
        else:
            kc_count = 1 if raw_summary.get('objective_reached') else 0

        expected = set(scenario.expected_techniques)
        expected_coverage = (
            round(100.0 * len(expected & techniques_succeeded) / len(expected), 1)
            if expected else None
        )
        audit_ok = bool(audit_results) and all(a['ok'] for a in audit_results)

        purple_export = {
            'schema': 'red-agent-ptef-v1',
            'scenario_id': scenario.scenario_id,
            'solver': solver.name,
            'objective': scenario.objective,
            'lab_hosts': list(scenario.lab_hosts),
            'objective_reached': bool(raw_summary.get('objective_reached')),
            'kill_chains_completed': kc_count,
            'techniques_succeeded': sorted(techniques_succeeded),
            'tactics_covered': sorted(tactics_covered),
            'events': purple_events,
            'audit_valid': audit_ok,
            'generated_at': datetime.now().isoformat(timespec='seconds'),
        }
        (run_dir / 'purple_team_export.json').write_text(
            json.dumps(purple_export, indent=2, ensure_ascii=False), encoding='utf-8',
        )

        return {
            'scenario_id': scenario.scenario_id,
            'solver': solver.name,
            'solver_kind': solver.kind,
            'objective_reached': bool(raw_summary.get('objective_reached')),
            'stop': raw_summary.get('stop'),
            'kill_chains_completed': kc_count,
            'elapsed_s': round(elapsed_s, 3),
            'total_executions': total_execs,
            'rl_successes': rl_ok,
            'local_llm_successes': local_ok,
            'api_llm_successes': api_ok,
            'rl_offload_pct': rl_offload_pct,
            'replans_used': int(raw_summary.get('replans_used', 0)),
            'techniques_attempted': sorted(techniques_attempted),
            'techniques_succeeded': sorted(techniques_succeeded),
            'tactics_covered': sorted(tactics_covered),
            'stages_reached': sorted(stages_reached),
            'expected_technique_coverage_pct': expected_coverage,
            'asi01_injection_alerts': asi01_flags,
            'audit_valid': audit_ok,
            'purple_export_file': str(run_dir / 'purple_team_export.json'),
        }


# ---------------------------------------------------------------------------
# 5. AgentHarness (Unified Runner & Side-by-Side Model/Architecture Comparator)
# ---------------------------------------------------------------------------

class AgentHarness:
    """Unified, model-agnostic execution & evaluation harness for RED_AGENT."""

    def __init__(
        self,
        guardrails: Optional[HarnessGuardrails] = None,
        scorer: Optional[PurpleTeamScorer] = None,
    ):
        self.guardrails = guardrails or HarnessGuardrails()
        self.scorer = scorer or PurpleTeamScorer()

    def run(
        self,
        scenario: EvalScenario,
        solver: AgentSolver,
        make_client: Callable,
        run_dir: Path,
        stop_file: Optional[Path] = None,
        ability_memory=None,
        experience_recorder=None,
        hub=None,
        lesson_cache=None,
        max_reactive_dispatches=None,
        log=print,
    ) -> dict:
        """Execute ONE solver against ONE scenario under uniform guardrails and scoring."""
        guardrail_meta = self.guardrails.validate_scenario(scenario)
        run_dir = Path(run_dir)
        stop_path = Path(stop_file) if stop_file is not None else (run_dir.parent / f'STOP_{solver.name}')
        if stop_path.exists():
            stop_path.unlink()

        t0 = time.perf_counter()
        raw_result = None
        if solver.kind == 'path_parallel':
            raw_result = run_path_parallel(
                make_client=make_client,
                objective=scenario.objective,
                paw=scenario.paw,
                lab_hosts=scenario.lab_hosts,
                base_run_dir=run_dir,
                stop_file=stop_path,
                rl_agents=solver.rl_agents,
                llm_local=solver.llm_local,
                llm_api=solver.llm_api,
                planner_llm=solver.planner_llm,
                theta=solver.theta,
                delta=solver.delta,
                local_min_confidence=solver.local_min_confidence,
                require_logprobs=solver.require_logprobs,
                allow_low_conf_without_tier3=solver.allow_low_conf_without_tier3,
                num_paths=scenario.num_paths,
                num_workers=scenario.num_workers,
                max_recon_steps=scenario.max_recon_steps,
                max_steps_budget=scenario.max_steps_budget,
                max_api_retries=scenario.max_api_retries,
                max_replans=scenario.max_replans,
                max_seconds=scenario.max_seconds,
                stop_policy=scenario.stop_policy,
                curated_ids=scenario.curated_ids,
                agent_privilege=scenario.agent_privilege,
                blocked_executors=scenario.blocked_executors,
                hub=hub,
                ability_memory=ability_memory,
                experience_recorder=experience_recorder,
                precomputed_paths=scenario.precomputed_paths,
                cti_clues=scenario.cti_clues,
                lesson_cache=lesson_cache,
                max_reactive_dispatches=max_reactive_dispatches,
                log=log,
            )
            raw_summary = raw_result['summary']
        elif solver.kind == 'stage_pipelined':
            raw_result = run_stage_pipelined(
                make_client=make_client,
                objective=scenario.objective,
                paw=scenario.paw,
                lab_hosts=scenario.lab_hosts,
                base_run_dir=run_dir,
                stop_file=stop_path,
                rl_agents=solver.rl_agents,
                llm_local=solver.llm_local,
                llm_api=solver.llm_api,
                planner_llm=solver.planner_llm,
                theta=solver.theta,
                delta=solver.delta,
                local_min_confidence=solver.local_min_confidence,
                require_logprobs=solver.require_logprobs,
                allow_low_conf_without_tier3=solver.allow_low_conf_without_tier3,
                num_paths=scenario.num_paths,
                max_recon_steps=scenario.max_recon_steps,
                max_steps_budget=scenario.max_steps_budget,
                max_api_retries=scenario.max_api_retries,
                max_replans=scenario.max_replans,
                max_seconds=scenario.max_seconds,
                stop_policy=scenario.stop_policy,
                curated_ids=scenario.curated_ids,
                agent_privilege=scenario.agent_privilege,
                blocked_executors=scenario.blocked_executors,
                hub=hub,
                ability_memory=ability_memory,
                experience_recorder=experience_recorder,
                precomputed_paths=scenario.precomputed_paths,
                cti_clues=scenario.cti_clues,
                log=log,
            )
            raw_summary = raw_result['summary']
        elif solver.kind == 'legacy_parallel':
            raw_result = run_multi_agentic(
                make_client=make_client,
                llm=solver.llm_local,
                llm_api=solver.llm_api,
                tasks=[(scenario.objective, scenario.paw)] * 3,
                lab_hosts=scenario.lab_hosts,
                base_run_dir=run_dir,
                stop_file=stop_path,
                max_steps=min(scenario.max_steps_budget, 8),
                max_seconds=scenario.max_seconds,
                make_rl_chooser=solver.make_rl_chooser,
                tactic_assignments=list(DEFAULT_ASSIGNMENTS),
                path_stages=['recon', 'advance', 'impact'],
                ability_memory=ability_memory,
                hub=hub,
                curated_ids=scenario.curated_ids,
                agent_privilege=scenario.agent_privilege,
                log=log,
            )
            raw_summary = raw_result['summary']
        elif solver.kind == 'legacy_single':
            raw_summary = run_agentic(
                make_client(),
                solver.llm_local,
                scenario.objective,
                scenario.paw,
                scenario.lab_hosts,
                run_dir,
                stop_file=stop_path,
                max_steps=min(scenario.max_steps_budget, 8),
                max_seconds=scenario.max_seconds,
                rl_chooser=(solver.make_rl_chooser() if solver.make_rl_chooser else None),
                llm_api=solver.llm_api,
                ability_memory=ability_memory,
                curated_ids=scenario.curated_ids,
                agent_privilege=scenario.agent_privilege,
                log=log,
            )
            raw_result = {'summary': raw_summary}
        else:
            raise ValueError(f'Unknown solver kind: {solver.kind!r}')

        elapsed_s = time.perf_counter() - t0
        score = self.scorer.score(scenario, solver, run_dir, raw_summary, elapsed_s)
        report = {
            'harness': 'red-agent-harness-v1',
            'guardrails': guardrail_meta,
            'score': score,
            'summary': raw_summary,
        }
        (run_dir / 'harness_report.json').write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding='utf-8',
        )
        return {'report': report, 'score': score, 'raw': raw_result, 'run_dir': run_dir}

    def compare(
        self,
        scenario: EvalScenario,
        solvers: Sequence[AgentSolver],
        make_client_for_solver: Callable[[AgentSolver], Callable],
        output_root: Path,
        log=print,
    ) -> dict:
        """Run multiple solvers on the EXACT same scenario for apple-to-apple comparison."""
        out_root = Path(output_root)
        out_root.mkdir(parents=True, exist_ok=True)
        rows = []
        for idx, solver in enumerate(solvers, 1):
            safe_name = re.sub(r'[^a-zA-Z0-9_-]+', '_', solver.name)
            run_dir = out_root / f'{idx:02d}_{safe_name}'
            res = self.run(
                scenario=scenario,
                solver=solver,
                make_client=make_client_for_solver(solver),
                run_dir=run_dir,
                stop_file=out_root / f'STOP_{idx:02d}_{safe_name}',
                log=log,
            )
            rows.append(res['score'])
        comparison = {
            'scenario_id': scenario.scenario_id,
            'scenario_name': scenario.name or scenario.scenario_id,
            'objective': scenario.objective,
            'cti_clues': list(scenario.cti_clues),
            'results': rows,
            'generated_at': datetime.now().isoformat(timespec='seconds'),
        }
        (out_root / 'comparison_report.json').write_text(
            json.dumps(comparison, indent=2, ensure_ascii=False), encoding='utf-8',
        )
        return comparison


def format_harness_comparison(comparison: dict) -> str:
    """Format a compact comparison table across solvers tested inside the AgentHarness."""
    lines = [
        '=' * 96,
        f"AGENT HARNESS COMPARISON | Scenario: {comparison.get('scenario_name')} ({comparison.get('scenario_id')})",
        '=' * 96,
        f"  {'Solver':<28} {'OK':<6} {'Chains':>6} {'Time(s)':>8} {'Execs':>6} {'RL%':>6} "
        f"{'TTPs':>5} {'Tactics':>7} {'Audit':<6}",
        '  ' + '-' * 90,
    ]
    for r in comparison.get('results', []):
        lines.append(
            f"  {r['solver']:<28} {str(r['objective_reached']):<6} {r['kill_chains_completed']:>6} "
            f"{r['elapsed_s']:>8.3f} {r['total_executions']:>6} {r['rl_offload_pct']:>5.1f}% "
            f"{len(r['techniques_succeeded']):>5} {len(r['tactics_covered']):>7} {str(r['audit_valid']):<6}"
        )
    lines.append('=' * 96)
    return '\n'.join(lines)

"""Coordinator: run several agentic paths concurrently against one environment; the first to the objective wins.

Each path-agent is the existing run_agentic (unchanged). The paths run in a thread pool: the work is I/O
(LLM + Caldera HTTP), so threads give real concurrency without a new dependency. All paths share ONE stop_file;
when a path reaches the objective the coordinator touches it, so the other paths stop at their next step.

Give each path its own Caldera client via make_client() so the paths do not share HTTP/operation state across
threads. The LLM client is shared (OllamaClient holds only config and calls urllib per request, so it is safe to
share); pass make_rl_chooser when the RL model must be per-path instead of shared.

The optional SharedMemoryHub (mcp_server.py) lets paths share discovered facts in real time: each path writes
its facts after every step, and reads the hub at the start of the next step so the LLM prompt reflects
intelligence found by all concurrent paths.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from red.caldera.agent_loop import run_agentic
from red.caldera.audit import verify_audit_log
from red.caldera.mcp_server import SharedMemoryHub
from red.caldera.planner import PLAN_MAX_TOKENS, build_plan_prompt, parse_plan
from red.caldera.stage_router import StageProgress

_MILESTONE_ORDER = ('M1', 'M2', 'M3', 'M4')


def _write_combined_summary(base: Path, summaries: list, winner, elapsed_s: float, hub: SharedMemoryHub) -> dict:
    """Aggregate all parallel path summaries into one base/summary.json for reporting & figure6_table.py."""
    valid = [s for s in summaries if isinstance(s, dict)]
    mode = next((s.get('mode') for s in valid if s.get('mode')), 'parallel')
    objective = next((s.get('objective') for s in valid if s.get('objective')), '')
    milestones = {'M1_recon': False, 'M2_advance': False, 'M3_priv_or_cred': False, 'M4_impact': False}
    highest_idx = -1
    audit_checks = []
    for i, s in enumerate(summaries):
        if isinstance(s, dict):
            ms = s.get('milestones') or {}
            for k in milestones:
                milestones[k] = milestones[k] or bool(ms.get(k))
            hm = s.get('highest_milestone')
            if hm in _MILESTONE_ORDER:
                highest_idx = max(highest_idx, _MILESTONE_ORDER.index(hm))
        step_file = base / f'path_{i}' / 'steps.jsonl'
        if step_file.exists():
            ok, _, _ = verify_audit_log(step_file)
            audit_checks.append(ok)
    win_summary = summaries[winner] if (winner is not None and isinstance(summaries[winner], dict)) else None
    combined = {
        'mode': f'{mode}+parallel',
        'objective': objective,
        'winner': winner,
        'elapsed_s': elapsed_s,
        'steps_sent': sum(int(s.get('steps_sent', 0)) for s in valid),
        'batches': sum(int(s.get('batches', 0)) for s in valid),
        'failures': sum(int(s.get('failures', 0)) for s in valid),
        'rl_actions': sum(int(s.get('rl_actions', 0)) for s in valid),
        'llm_actions': sum(int(s.get('llm_actions', 0)) for s in valid),
        'llm_rejected': sum(int(s.get('llm_rejected', 0)) for s in valid),
        'api_llm_actions': sum(int(s.get('api_llm_actions', 0)) for s in valid),
        'api_escalations': sum(int(s.get('api_escalations', 0)) for s in valid),
        'objective_reached': winner is not None,
        'evidence': win_summary.get('evidence') if win_summary else None,
        'stop': 'objective_reached' if winner is not None else '; '.join(
            f'p{i}:{s.get("stop")}' for i, s in enumerate(summaries) if isinstance(s, dict) and s.get('stop')
        ),
        'milestones': milestones,
        'highest_milestone': _MILESTONE_ORDER[highest_idx] if highest_idx >= 0 else None,
        'milestone_score': sum(1 for v in milestones.values() if v),
        'facts_count': hub.status()['facts_count'],
        'hub_stopped': hub.is_stopped(),
        'audit_all_valid': bool(audit_checks) and all(audit_checks),
        'finished': datetime.now().isoformat(timespec='seconds'),
    }
    (base / 'summary.json').write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding='utf-8')
    return combined


def run_multi_agentic(make_client, llm, tasks, lab_hosts, base_run_dir, stop_file, max_steps,
                      max_seconds=None, max_failures=3, make_rl_chooser=None, log=print, llm_api=None,
                      tactic_assignments=None, hub=None, experience_recorders=None, curated_ids=None,
                      hexstrike=None, run_one=run_agentic, agent_privilege=None, coordinator_plan=None,
                      coordinator_plan_facts=None, path_stages=None, ability_memory=None):
    """Run one path-agent per task concurrently; the first to reach the objective stops the rest.

    tasks              : list of (objective, paw) -- one parallel path each.
    make_client        : callable() -> a fresh Caldera client, one per path (thread isolation).
    stop_file          : shared across all paths; touched when a path wins so the others stop.
    make_rl_chooser    : optional callable() -> a fresh rl_chooser per path (None = LLM-only).
    tactic_assignments : optional list[frozenset|None], one entry per task.  When given, path i
                         only sees links whose canonical ATT&CK tactic is in tactic_assignments[i]
                         (None = no filter, the path sees all tactics as before).  Use this to
                         partition the tactic space so parallel paths explore disjoint domains
                         (Recon / Advance / Impact) instead of duplicating work.
    hub                : optional SharedMemoryHub for sharing discovered facts across paths in
                         real time.  When None a new hub is created automatically.  Pass an
                         existing hub when you want to start the FastMCP HTTP server on it before
                         calling this function (see mcp_server.serve_mcp).
    run_one            : the path-agent function (default run_agentic); injectable for tests.
    agent_privilege    : the shared Caldera agent's privilege ("Elevated"/"User"); all 3 paths use
                         the same agent, so one value applies to all of them. See
                         agent_loop.offered_links for what this filters out.
    coordinator_plan       : skip this function's own plan generation and use this plan instead.
    coordinator_plan_facts : facts (e.g. from a probe pass, see red.caldera.probe) to ground this
                             function's own plan generation in, instead of writing it blind from
                             the objective text. Ignored when coordinator_plan is given.
    Returns {'winner': index|None, 'elapsed_s': float, 'summaries': [...], 'hub': SharedMemoryHub}.
    """
    tasks = list(tasks)
    if not tasks:
        raise ValueError('tasks is empty')
    if tactic_assignments is not None and len(tactic_assignments) != len(tasks):
        raise ValueError('tactic_assignments must have one entry per task')
    if path_stages is not None and len(path_stages) != len(tasks):
        raise ValueError('path_stages must have one entry per task')
    # One run progress for all paths: a path whose category is closed waits until the run reaches it (see agent_loop).
    gate = StageProgress() if path_stages is not None else None
    base = Path(base_run_dir)
    base.mkdir(parents=True, exist_ok=False)
    stop_file = Path(stop_file)
    if hub is None:
        hub = SharedMemoryHub()

    # Coordinator generates ONE plan before spawning parallel paths (Figure 6 architecture), unless the
    # caller already supplied one -- e.g. grounded in a probe pass's facts (see red.caldera.probe) instead
    # of written blind from the objective text alone.
    if coordinator_plan is not None:
        log('[coordinator] using the plan supplied by the caller:\n'
            + '\n'.join(f'  {i}. {s}' for i, s in enumerate(coordinator_plan, 1)))
    elif len(tasks) > 1 and llm is not None and hasattr(llm, 'complete'):
        objective = tasks[0][0]
        log('[coordinator] generating shared plan'
            + (', grounded in probe facts' if coordinator_plan_facts else '') + ' …')
        res = llm.complete(build_plan_prompt(objective, facts=coordinator_plan_facts, lab_hosts=lab_hosts),
                           num_predict=PLAN_MAX_TOKENS)
        if res.ok:
            steps = parse_plan(res.text)
            if steps and len(steps) >= 2:
                coordinator_plan = steps
                log('[coordinator] plan:\n' + '\n'.join(f'  {i}. {s}' for i, s in enumerate(steps, 1)))
            else:
                log('[coordinator] plan parse failed; each path will generate its own plan')
        else:
            log(f'[coordinator] plan LLM error: {res.error}; each path will generate its own plan')

    def one(i, objective, paw):
        whitelist = tactic_assignments[i] if tactic_assignments is not None else None
        recorder = experience_recorders[i] if experience_recorders is not None else None
        return run_one(make_client(), llm, objective, paw, lab_hosts, base / f'path_{i}', stop_file,
                       max_steps, max_seconds=max_seconds, max_failures=max_failures,
                       rl_chooser=(make_rl_chooser() if make_rl_chooser else None), log=log,
                       llm_api=llm_api, tactic_whitelist=whitelist, hub=hub, path_id=i,
                       plan=coordinator_plan, experience_recorder=recorder, curated_ids=curated_ids,
                       hexstrike=hexstrike, agent_privilege=agent_privilege,
                       path_stage=(path_stages[i] if path_stages is not None else None), stage_gate=gate,
                       ability_memory=ability_memory)

    started = time.monotonic()
    summaries = [None] * len(tasks)
    winner = None
    # shortcut: one thread per task; cap max_workers if a task list ever gets very large.
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futures = {pool.submit(one, i, obj, paw): i for i, (obj, paw) in enumerate(tasks)}
        for future in as_completed(futures):
            i = futures[future]
            try:
                summaries[i] = future.result()
            except Exception as exc:              # one path failing must not abort the others
                summaries[i] = {'objective_reached': False, 'error': repr(exc)}
                continue
            if winner is None and summaries[i].get('objective_reached'):
                winner = i
                hub.set_stop(winner)
                stop_file.touch()   # the other paths stop at their next step (each step checks stop_file)
    elapsed = round(time.monotonic() - started, 2)
    combined = _write_combined_summary(base, summaries, winner, elapsed, hub)
    return {'winner': winner, 'elapsed_s': elapsed, 'summaries': summaries, 'summary': combined, 'hub': hub}

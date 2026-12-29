"""Agentic Caldera run (menu g). A person writes the objective in words and sets the limits once.

For each run the LLM planner (see planner.py) first writes a short plan. For each step it picks up to three abilities
from a short list. The list is built from the objective, the plan and the memory of the run, and it can mix tactics.
The three abilities are sent together, so they run on one beacon. The run stops when the objective is reached with a
quote from the real output, or when a limit or a safety stop applies.

RL+LLM mode (an rl_chooser is given): when the Confidence Gate passes, the RL action is the only action of the step and
the LLM is not asked. Otherwise the LLM picks ONE action, and it is sent only when at least half of the RL heads rank it
first (RlChooser.vote). A refused LLM action sends nothing; see the stop reasons below.

Stop reasons (summary.json, key 'stop'):
  objective_reached        the planner said done, and its quote is really in the output
  budget_used              the step ceiling is used up; the objective is not reached
  time_limit               the time ceiling is used up
  stop_file                the STOP file exists
  operation_finished       the operation is finished on the server
  no_allowed_candidate     the server offers nothing that is not blocked and not already sent
  planner_stopped: <why>   the planner itself answers ACTION: STOP with a reason (objective done or not reachable)
  planner_no_valid_choice  the LLM gave no valid answer; nothing is sent
  scope: ...               a link is outside the lab host or outside the offered list; nothing in that step is sent
  link status X            a link waits for a person on the Caldera server (untrusted, high_viz)
  N batches failed in a row   N steps in a row had no successful link
  N steps rejected by Acceptance Gate in a row   RL+LLM mode: N LLM actions in a row were refused (nothing sent)
  objective_unverified     the planner claimed the objective, but the check step did not show it; the run stops

An ability is never offered to the planner when:
  - its name contains a blocked word (action_scope.FORBIDDEN_NAME_WORDS),
  - its command still has an unfilled Caldera fact variable (#{...}), so it cannot run as it is,
  - it would cut the agent's own control (restart, shutdown, logoff, Wi-Fi off),
  - once the run has seen that the Atomic Red Team module is missing, its command needs that module.
Output text is data from the target. It is labelled as data in every prompt.
"""
import inspect
import json
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from red import config as _cfg
from red.caldera.action_scope import PARTITION_TACTICS, forbidden_reason
from red.caldera.audit import AuditChain, risk_tier
from red.caldera.facts import extract_facts
from red.caldera.mapping import tactic_class
from red.caldera.memory import RunMemory
from red.caldera.mission import DEFAULT_MISSION, MilestoneTracker, derive_subgoal, has_av_block
from red.caldera.planner import (BATCH_MAX, CHECK_MAX_TOKENS, CHOICE_MAX_TOKENS, PLAN_MAX_TOKENS, SHORTLIST_SIZE,
                                 build_choice_prompt, build_done_prompt, build_plan_prompt, evidence_in_output,
                                 notes_text, objective_terms, parse_batch, parse_done, parse_plan, phrases_shown,
                                 relevance_score, required_phrases, shortlist)
from red.caldera.runner import _new_facts
from red.caldera.scope import Scope, ScopeViolation, plain_command, scope_problem
from red.caldera.ability_memory import AbilityMemory, command_families, family_key, is_timeout_status, outcome_ok
from red.caldera.stage_router import StageProgress, stage_candidates, stage_links, stage_open

OK_STATUS = '0'


def _sendable_verdict(link, own_hosts):
    """Safety/legality screen used when the RL Confidence Gate has DEFERRED (RL not confident): the LLM decides, and a
    candidate is accepted only if scope_problem() finds nothing wrong with it. That is the same check Scope.check_link
    runs before sending, so a candidate accepted here is never refused later. The ability is already in the offered
    allow-list (shortlist is a subset of the offered links). Mapping to a tactic is NOT required: an allow-listed-but-
    unmapped action is allowed (so one unmapped guess no longer ends the run). No RL majority vote -- requiring RL to
    endorse the LLM exactly where RL admitted low confidence cancelled the LLM layer."""
    problem = scope_problem(link, own_hosts)
    ok = problem is None
    return {'accepted': ok, 'reason': 'sendable' if ok else f'off-scope-{problem[0]}',
            'mapped': bool(tactic_class(getattr(link, 'tactic', None))), 'votes': None, 'heads': None, 'stage': None}


def select_accepted_batch(candidate_indices, vote_fn, cap):
    """Screen several LLM candidate indices through the Acceptance Gate and keep every accepted one, up to ``cap``.

    ``vote_fn(index)`` returns the gate verdict dict ({'accepted': bool, 'votes', 'heads', 'stage', ...}). Returns
    (accepted_indices, tried) where ``tried`` records each candidate's verdict for the step log. This is the
    multi-attack-per-step core: on one beacon the agent sends ALL accepted candidates together instead of one.
    """
    batch, tried = [], []
    for cand in candidate_indices:
        v = vote_fn(cand)
        tried.append({'index': cand, 'accepted': v['accepted'], 'votes': v.get('votes'),
                      'heads': v.get('heads'), 'stage': v.get('stage')})
        if v['accepted'] and len(batch) < cap:
            batch.append(cand)
    return batch, tried
HUMAN_STATUSES = frozenset({'untrusted', 'high_viz'})

ATOMIC_MISSING = 'PathToAtomicsFolder'   # the text that marks a command which needs the Atomic Red Team module on the VM
PLACEHOLDER = '#{'                        # a Caldera fact variable that is not filled in: the ability cannot run as it is
CONTROL_NAMES = ('restart system', 'logoff system', 'shutdown system', 'disrupt wifi')   # would cut the agent's control
CONTROL_COMMAND = re.compile(r'\bshutdown\b|\bRestart-Computer\b|\bStop-Computer\b|\blogoff\b', re.I)
# Fail-closed safety command filter against disabling host security monitoring,
# clearing audit logs, or wiping system recovery -- enforced on decoded command text regardless of ability name.
SAFETY_COMMAND = re.compile(
    r'DisableRealtimeMonitoring|DisableAntiSpyware|Set-MpPreference|Add-MpPreference'
    r'|sc\s+stop\s+WinDefend|net\s+stop\s+(?:WinDefend|MpsSvc)'
    r'|wevtutil\s+cl\b|Clear-EventLog|Remove-EventLog'
    r'|vssadmin\s+delete\s+shadows|bcdedit[^\n]*recoveryenabled\s+no',
    re.I,
)


def _is_control(link, command):
    name = (link.name or '').lower()
    return (any(word in name for word in CONTROL_NAMES)
            or bool(CONTROL_COMMAND.search(command))
            or bool(SAFETY_COMMAND.search(command)))


def offered_links(links, blocked=frozenset(), tactic_whitelist=None, curated_ids=None, agent_privilege=None,
                  blocked_executors=()):
    """The links the planner may see. See the list at the top of this module for what is left out.

    tactic_whitelist: when given, only links whose tactic is in the set are offered. The tactic is
    tactic_class()'s canonical name when it maps (the 8 classes the RL agent knows), otherwise the
    raw Caldera tactic string. A link is only ever let through unfiltered when that tactic is
    outside PARTITION_TACTICS (Caldera plugin noise, or the 'multiple' tag -- not tied to one
    domain, so every path may offer it).
    curated_ids: when given (a frozenset of ability_id strings built from local YAML files),
    only links whose ability_id is in the set are offered.  This keeps the LLM/RL pool focused
    on relevant ATT&CK abilities and prevents Caldera plugin noise from reaching the planner.
    agent_privilege: the current agent's privilege ("Elevated" or "User", from Caldera's agent
    list). When given and not "Elevated", links that need an elevated agent (link.privilege ==
    "Elevated") are left out -- they would only fail with "Access is denied" on an unprivileged
    agent, wasting a step and a batch slot. Checked once per run, not re-checked mid-run: if a
    privilege-escalation ability succeeds, this list only reflects the agent's privilege at the
    start of the run.
    blocked_executors: executor names (e.g. ('cmd',)) to skip whenever other executors (e.g. 'psh')
    are available in the filtered pool.
    """
    out = []
    for link in links:
        if curated_ids is not None and link.ability_id not in curated_ids:
            continue
        if forbidden_reason({'name': link.name, 'tactic': link.tactic}) is not None:
            continue
        if tactic_whitelist is not None:
            canonical = tactic_class(link.tactic)
            raw = canonical or (link.tactic or '').strip().lower()
            if raw in PARTITION_TACTICS and raw not in tactic_whitelist:
                continue
        if agent_privilege is not None and agent_privilege != 'Elevated' and link.privilege == 'Elevated':
            continue
        command = plain_command(link.command)
        if PLACEHOLDER in command or _is_control(link, command):
            continue
        if 'atomic' in blocked and ATOMIC_MISSING in command:
            continue
        out.append(link)
    if blocked_executors and out:
        skip = {str(e).strip().lower() for e in blocked_executors if e}
        preferred = [link for link in out if (link.executor or '').strip().lower() not in skip]
        if preferred:
            return preferred
    return out


def _ask_choice(llm, prompt, count, max_n=BATCH_MAX):
    """(kind, value, reply, error). kind 'stop': value is the reason. kind 'indices': value is the list of numbers.
    kind 'none': nothing valid, value is None."""
    res = llm.complete(prompt, num_predict=CHOICE_MAX_TOKENS)
    if not res.ok:
        return 'none', None, '', res.error or 'llm failed'
    kind, value = parse_batch(res.text, count, max_n)
    return kind, value, res.text, None


def _refusal(what, error, reply):
    why = error or ('reply format invalid' if reply else 'no reply')
    return f'planner_no_valid_choice ({what}: {why})'


def _objective_check(llm, objective, raw):
    """Ask the planner whether the objective is reached. A 'yes' counts only with a quote that is in the output."""
    res = llm.complete(build_done_prompt(objective, raw), num_predict=CHECK_MAX_TOKENS)
    if not res.ok:
        return {'done': False, 'evidence': '', 'verified': False, 'reply': '', 'error': res.error}
    done, evidence = parse_done(res.text)
    verified = done and evidence_in_output(evidence, raw)
    return {'done': done, 'evidence': evidence, 'verified': verified, 'reply': res.text[:300], 'error': None,
            'claimed_without_evidence': done and not verified}


def _log(steps, step, link, choice, status, output=None, link_id=None, check=None, audit_chain=None):
    rec = {'step': step, 'time': datetime.now().isoformat(timespec='seconds'), 'status': status,
           'ability_id': link.ability_id if link else None,
           'ability_name': link.name if link else None,
           'executor': link.executor if link else None,
           'technique': link.technique_id if link else None,
           'target': link.target if link else None,
           'risk': risk_tier(link.tactic) if link else None,
           'link_id': link_id,
           'choice': choice}
    if output is not None:
        rec['output'] = output
    if check is not None:
        rec['objective_check'] = check
    if audit_chain is not None:
        rec = audit_chain.seal(rec)
    steps.write(json.dumps(rec, ensure_ascii=False, default=str) + '\n')
    steps.flush()


def _ask_plan(llm, prompt):
    """(kind, steps, reply, error). kind 'plan' gives the steps; anything else gives None steps."""
    res = llm.complete(prompt, num_predict=PLAN_MAX_TOKENS)
    if not res.ok:
        return 'none', None, '', res.error or 'llm failed'
    steps = parse_plan(res.text)
    if not steps:
        return 'none', None, res.text, None
    return 'plan', steps, res.text, None


def _finish(run_dir, summary):
    summary['finished'] = datetime.now().isoformat(timespec='seconds')
    (run_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')


def _hold_until_open(progress, path_stage, elevated, stop_file, max_wait_s, poll_s, log):
    """None when this path may act now. Otherwise the reason to stop. A path whose category is closed waits here until
    the run reaches that category. It stops early when no running path is left that could open the category."""
    if path_stage is None or stage_open(path_stage, progress.stage(elevated)):
        return None
    progress.set_waiting(True)
    waited = 0.0
    try:
        log(f'[{path_stage}] waiting: the run is in {progress.stage(elevated)}; this path waits for its stage')
        while True:
            if stop_file.exists():
                return 'stop_file'
            if progress.stalled():
                return f'stage_closed: {path_stage} never opened (no running path can open it)'
            if waited >= max_wait_s:
                return f'stage_closed: {path_stage} not open after {max_wait_s:.0f}s'
            time.sleep(poll_s)
            waited += poll_s
            if stage_open(path_stage, progress.stage(elevated)):
                log(f'[{path_stage}] open now')
                return None
    finally:
        progress.set_waiting(False)


def run_agentic(*args, stage_gate=None, path_stage=None, stage_wait_s=600.0, stage_poll_s=2.0, **kwargs):
    """The agent loop for one path. The arguments are those of _run_agentic, which does the work.

    stage_gate  : StageProgress shared by the paths of one run. None gives this path a private one (single path).
    path_stage  : the category this path owns (recon, advance or impact). The path acts only while the run has reached
                  that category; until then it waits. None = no lock, the router's stage is used.
    stage_wait_s, stage_poll_s : the longest wait for a closed category, and how often it is checked, in seconds.
    """
    gate = stage_gate if stage_gate is not None else StageProgress()
    gate.start()
    try:
        return _run_agentic(*args, stage_gate=gate, path_stage=path_stage, stage_wait_s=stage_wait_s,
                            stage_poll_s=stage_poll_s, **kwargs)
    finally:
        gate.finish()


def _run_agentic(client, llm, objective, paw, lab_hosts, run_dir, stop_file, max_steps, max_seconds=None,
                max_failures=3, rl_chooser=None, experience_recorder=None, log=print, llm_api=None,
                tactic_whitelist=None, hub=None, path_id=0, plan=None, curated_ids=None,
                hexstrike=None, agent_privilege=None, seed_facts=None, fact_threshold=None,
                stage_gate=None, path_stage=None, stage_wait_s=600.0, stage_poll_s=2.0, ability_memory=None):
    objective = (objective or '').strip()
    if not objective:
        raise ValueError('the objective is empty')
    if not lab_hosts:
        raise ValueError('the lab host list is empty')
    if not 1 <= max_steps <= 20:
        raise ValueError('max_steps must be between 1 and 20')
    if max_seconds is not None and max_seconds <= 0:
        raise ValueError('max_seconds must be above 0')
    if max_failures < 1:
        raise ValueError('max_failures must be at least 1')
    stop_file = Path(stop_file)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    memory = RunMemory()
    if seed_facts:
        # Facts from a probe pass (or another path's hub) known before this run's own first step.
        memory.add_facts(seed_facts)
    if rl_chooser is not None:
        mode = 'rl+llm+api' if llm_api is not None else 'rl+llm'
    else:
        mode = 'llm+api' if llm_api is not None else 'llm'
    audit_chain = AuditChain()
    milestones = MilestoneTracker()
    blocked_counts = Counter()
    accumulated_outputs = []   # successful raw outputs kept across steps for multi-part objective verification
    summary = {'objective': objective, 'planner': getattr(llm, 'model', ''), 'mode': mode, 'paw': paw,
               'max_steps': max_steps, 'steps_sent': 0, 'batches': 0, 'failures': 0,
               'rl_actions': 0, 'llm_actions': 0, 'llm_rejected': 0, 'api_llm_actions': 0, 'api_llm_rejected': 0,
               'api_escalations': 0,
               'objective_reached': False, 'evidence': None,
               'stop': None, 'started': datetime.now().isoformat(timespec='seconds'), 'blocked': [], 'plan': [],
               'unverified_claims': 0, 'required': list(required_phrases(objective))}
    own_hosts = {h.lower() for h in lab_hosts}
    started = time.monotonic()
    consecutive = 0
    blocked = set()   # families of abilities that this run has learned not to offer (see ATOMIC_MISSING)
    run_families = set()   # ability families that timed out or are missing in this run (see ability_memory)
    ability_memory = ability_memory or AbilityMemory()   # outcomes; kept across runs only when a path is given
    pending_check = False   # the planner claimed the objective but the output did not show it
    # Plan: use a pre-computed shared plan (parallel mode) or generate one now (single-path mode), grounded in
    # any facts already known (seed_facts, e.g. from a probe pass) instead of written blind from the objective.
    if plan is None:
        kind, plan, plan_reply, plan_err = _ask_plan(llm, build_plan_prompt(objective, facts=memory.facts, lab_hosts=lab_hosts))
        if kind == 'plan' and len(plan) < 2:
            kind, plan, plan_reply, plan_err = _ask_plan(llm, build_plan_prompt(objective, facts=memory.facts, lab_hosts=lab_hosts))
        if kind != 'plan':
            summary['stop'] = _refusal('plan', plan_err, plan_reply)
            summary['facts'] = sorted(memory.facts)
            _finish(run_dir, summary)
            return summary
    summary['plan'] = plan
    if path_id == 0:
        log('plan:\n' + '\n'.join(f'  {i}. {step}' for i, step in enumerate(plan, 1)))
    with client.operation('red-agentic') as op_id, (run_dir / 'steps.jsonl').open('x', encoding='utf-8') as steps:
        summary['operation_id'] = op_id
        for step in range(1, max_steps + 1):
            if stop_file.exists():
                summary['stop'] = 'stop_file'
                break
            if max_seconds is not None and time.monotonic() - started >= max_seconds:
                summary['stop'] = 'time_limit'
                break
            if client.is_done(op_id):
                summary['stop'] = 'operation_finished'
                break
            held = _hold_until_open(stage_gate, path_stage, agent_privilege == 'Elevated', stop_file,
                                    stage_wait_s, stage_poll_s, log)
            if held is not None:
                summary['stop'] = held
                break
            blocked_execs = getattr(_cfg, 'CALDERA_BLOCKED_EXECUTORS', ())
            offered = memory.mask(offered_links(client.get_all_candidates(op_id, paw), frozenset(blocked),
                                                tactic_whitelist=tactic_whitelist, curated_ids=curated_ids,
                                                agent_privilege=agent_privilege, blocked_executors=blocked_execs))
            links = []
            for link in offered:
                why_blocked = ability_memory.blocked_reason(link, run_families)
                if why_blocked is not None:
                    blocked_counts[why_blocked] += 1
                    continue
                links.append(link)
            # Pull facts discovered by other parallel paths into local memory so the LLM
            # prompt (notes_text) and facts counters reflect the full shared picture.
            if hub is not None:
                memory.add_facts((f['kind'], f['value']) for f in hub.read_all())
            verifying = pending_check
            if verifying:
                # A claim was made but the output does not show it: this step may only check, never change the VM.
                links = [link for link in links if (link.tactic or '') == 'discovery']
            if not links:
                summary['stop'] = 'objective_unverified' if verifying else 'no_allowed_candidate'
                break
            # Stage router (red/caldera/stage_router.py): the run's category now (recon, advance or impact). Only that
            # category's tactics go to the specialist and to the LLM, so the choice is not noisy. An empty category
            # falls back to all links for this step, and the log says so.
            elevated = agent_privilege == 'Elevated'
            stage_gate.note_learned(bool(memory.facts))
            router_stage = stage_gate.stage(elevated)
            stage_why = f'router {router_stage}' + (f', path {path_stage}' if path_stage else '')
            if path_stage is not None:
                # A path only ever uses its own category. No fallback: an empty category ends this path.
                active, in_stage = path_stage, stage_links(links, path_stage)
                stage_used = path_stage
            else:
                # The router's stage. An empty stage falls back to the nearest earlier category, never to every link.
                active, in_stage = stage_candidates(links, router_stage)
                stage_used = active if active == router_stage else f'{active} (fallback from {router_stage})'
            if not in_stage:
                summary['stop'] = f'stage_no_candidate: {path_stage or router_stage}'
                break
            links = in_stage
            summary.setdefault('stage_steps', {})
            summary['stage_steps'][stage_used] = summary['stage_steps'].get(stage_used, 0) + 1
            history = memory.history_text()
            subgoal = derive_subgoal(
                stage_gate.foothold, memory.facts, elevated or stage_gate.priv_gained,
                stage_gate.advance_done, history_text=history,
            )
            short = shortlist(links, objective, plan, SHORTLIST_SIZE, history_text=history,
                              extra_terms=subgoal.focus_terms)
            notes = notes_text(memory.facts)

            # RL gate (solution overview, figure 6): when the Confidence Gate passes and the previous step did not fail,
            # the RL action is the step's action and the LLM is not asked. After a failure (consecutive >= 1), defer to
            # Layer 2 (On-Prem LLM) or Layer 3 (API LLM at consecutive >= 2) to reason over the error and recover.
            rl_pick = None
            rl_step_info = None
            if rl_chooser is not None and consecutive == 0:
                terms = objective_terms(objective, plan, history_text=history)
                terms.update(subgoal.focus_terms)
                rl_contexts = [{
                    'foothold': stage_gate.foothold,
                    'facts_count': len(memory.facts),
                    'elevated': elevated or stage_gate.priv_gained,
                    'advance_done': stage_gate.advance_done,
                    'consecutive_failures': consecutive,
                    'relevance': relevance_score(cand, terms),
                    'risk': risk_tier(cand.tactic),
                } for cand in short]
                choose_params = inspect.signature(rl_chooser.choose).parameters
                if 'contexts' in choose_params:
                    _rl_idx, rl_step_info = rl_chooser.choose(
                        short, stage=active, tick=step, horizon=max_steps, contexts=rl_contexts)
                else:
                    _rl_idx, rl_step_info = rl_chooser.choose(short, stage=active, tick=step, horizon=max_steps)
                if _rl_idx is not None and rl_step_info.get('gate_passed'):
                    rl_pick = short[_rl_idx]

            # The LLM offers up to BATCH_MAX candidates for this one step (both modes).
            # When Layer 3 (API LLM) is configured and On-Prem has failed 2+ steps in a row, escalate directly to Layer 3.
            llm_budget = BATCH_MAX
            subgoal_line = f'{subgoal.name}: {subgoal.directive}'
            choice_prompt = build_choice_prompt(
                objective, short, notes, history, plan, verify=verifying, batch_max=llm_budget,
                stage=active, privilege=agent_privilege, subgoal=subgoal_line,
            )
            escalated_stuck = False
            if rl_pick is None:
                if llm_api is not None and consecutive >= 2:
                    escalated_stuck = True
                    summary['api_escalations'] += 1
                    kind, value, reply, err = _ask_choice(llm_api, choice_prompt, len(short), max_n=llm_budget)
                else:
                    kind, value, reply, err = _ask_choice(llm, choice_prompt, len(short), max_n=llm_budget)
            else:
                kind, value, reply, err = 'indices', [], '', None

            if kind == 'stop':
                # Reject hallucinated completion claims (e.g. "root.txt already proven") when no link succeeded yet.
                stop_claims_done = any(w in (value or '').lower()
                                       for w in ('complete', 'proven', 'achieved', 'done', 'root.txt', 'objective'))
                if stop_claims_done and not accumulated_outputs:
                    kind, value, err = 'none', None, f'refused unverified stop claim: {value}'
                else:
                    # The planner decided by itself that the objective is done or cannot be reached. Its reason is kept.
                    summary['stop'] = f'planner_stopped: {value}'
                    _log(steps, step, None, {'planner': 'action', 'reply': reply[:300], 'rl_info': rl_step_info},
                         'not sent', audit_chain=audit_chain)
                    break

            verdict = None
            api_verdict = None
            if rl_pick is not None:
                batch, source = [rl_pick], 'RL'
            elif kind != 'indices':
                batch, source = [], ('api_llm' if escalated_stuck else 'LLM')
            elif rl_chooser is None:
                # LLM-only: the same screen as the RL path, so an off-scope pick is dropped here instead of ending the
                # whole run in Scope.check_link. The accepted picks still run together on the beacon.
                accepted_idx, tried = select_accepted_batch(
                    value[:llm_budget], lambda c: _sendable_verdict(short[c], own_hosts), llm_budget)
                batch = [short[i] for i in accepted_idx]
                source = 'api_llm' if escalated_stuck else 'LLM'
                if value and not accepted_idx:
                    err = 'every pick was refused by the scope screen'   # not a format problem
                verdict = {'accepted': bool(batch), 'batch_accepted': len(batch),
                           'mode': 'api_stuck_recovery' if escalated_stuck else 'llm_only', 'tried': tried}
            else:
                # RL Confidence Gate DEFERRED (RL not confident) -> the LLM decides this step.
                source = 'api_llm' if escalated_stuck else 'LLM'
                accepted_idx, tried = select_accepted_batch(
                    value[:llm_budget],
                    lambda c: _sendable_verdict(short[c], own_hosts),
                    BATCH_MAX)
                batch = [short[i] for i in accepted_idx]
                verdict = {'accepted': bool(batch), 'batch_accepted': len(batch),
                           'mode': 'api_stuck_recovery' if escalated_stuck else 'llm_decides', 'tried': tried}

            # Layer 3 (API LLM): cascade fallback when on-prem LLM produced no usable/sendable action.
            if not batch and not escalated_stuck and llm_api is not None:
                summary['api_escalations'] += 1
                api_kind, api_value, api_reply, api_err = _ask_choice(
                    llm_api,
                    build_choice_prompt(objective, short, notes, history, plan, verify=verifying, batch_max=1,
                                        stage=active, privilege=agent_privilege),
                    len(short), max_n=1,
                )
                if api_kind == 'indices' and api_value:
                    api_verdict = _sendable_verdict(short[api_value[0]], own_hosts)
                    if api_verdict['accepted']:
                        batch = [short[api_value[0]]]
                        source = 'api_llm'
                        verdict = api_verdict
                        reply = api_reply

            if not batch and rl_chooser is not None:
                # RL+LLM mode: no acceptable action this step (on-prem and API LLM both rejected or absent).
                summary['llm_rejected'] += 1
                if api_verdict is not None or escalated_stuck:
                    summary['api_llm_rejected'] += 1
                _log(steps, step, None, {'planner': 'action', 'reply': reply[:300], 'rl_info': rl_step_info,
                                         'error': err, 'acceptance': verdict}, 'not sent', audit_chain=audit_chain)
                consecutive += 1
                if consecutive >= max_failures:
                    summary['stop'] = f'{max_failures} steps rejected by Acceptance Gate in a row'
                    break
                continue

            if not batch:
                summary['stop'] = _refusal('action', err, reply)
                _log(steps, step, None, {'planner': 'action', 'reply': reply[:300], 'rl_info': rl_step_info,
                                         'error': err}, 'not sent', audit_chain=audit_chain)
                break
            ids = frozenset(candidate.ability_id for candidate in links)
            scope = Scope(paw=paw, lab_hosts=tuple(lab_hosts), allowed_abilities=ids, max_steps=max_steps,
                          stop_file=stop_file)
            try:
                for link in batch:
                    scope.check_link(link)
            except ScopeViolation as exc:
                summary['stop'] = f'scope: {exc}'
                for link in batch:
                    _log(steps, step, link, {'batch_size': len(batch), 'reply': reply[:300]}, 'not sent',
                         audit_chain=audit_chain)
                break
            choice_base = {'batch_size': len(batch), 'reply': reply[:300], 'rl_info': rl_step_info,
                           'source': source, 'acceptance': verdict, 'api_acceptance': api_verdict,
                           'stage': stage_used, 'stage_why': stage_why, 'subgoal': subgoal.name}
            # One open experience record per link, closed below once its outcome is known.
            if experience_recorder is not None:
                experience_recorder.record_batch(batch, tick=step)
            link_ids = [client.submit(op_id, link, allowed=set(ids)) for link in batch]
            statuses = [client.wait(op_id, link_id) for link_id in link_ids]
            summary['steps_sent'] += len(batch)
            summary['batches'] += 1
            if source == 'RL':
                summary['rl_actions'] += len(batch)
            elif source == 'api_llm':
                summary['api_llm_actions'] += len(batch)
            else:
                summary['llm_actions'] += len(batch)
            raws = []
            outputs = []
            facts_gained = []
            for link, link_id, status in zip(batch, link_ids, statuses):
                raw = client.get_link_result(op_id, link_id)
                raws.append(raw or '')
                ok_link = ability_memory.record(
                    link.ability_id, link.name, status, raw or '',
                    tactic=getattr(link, 'tactic', ''), command=getattr(link, 'command', ''),
                )
                stage_gate.note_success(link.tactic, ok=ok_link)
                av_blocked_link = has_av_block(raw or '')
                if is_timeout_status(status) or 'is not recognized' in (raw or '') or av_blocked_link:
                    # Timed out, missing command, or AV-blocked: no sibling of this ability/pattern is tried again.
                    run_families.add(family_key(link.name, fallback=link.ability_id))
                    if av_blocked_link:
                        run_families.update(command_families(getattr(link, 'command', '')))
                outputs.append(memory.record(step, link, status, raw))
                facts_before = len(memory.facts)
                memory.add_facts(_new_facts(extract_facts(raw), own_hosts))
                if memory.facts:
                    stage_gate.note_learned(True)
                facts_gained.append(len(memory.facts) - facts_before)
                milestones.update(link.tactic, ok_link, facts=memory.facts,
                                  priv_gained=stage_gate.priv_gained, raw_output=raw or '')
                # Publish all locally known facts to the shared hub so other paths benefit.
                # hub.write() deduplicates by (kind, value), so re-writing old facts is safe.
                if hub is not None:
                    for kind, value in memory.facts:
                        hub.write(kind, value, path_id)
                if ATOMIC_MISSING in (raw or '') and 'atomic' not in blocked:
                    # Learned from the output, not chosen by a person: the Atomic module is missing on the VM, so no
                    # ability that needs it is offered again in this run.
                    blocked.add('atomic')
                    summary['blocked'] = sorted(blocked)
            succeeded = [
                raw for link, raw, status in zip(batch, raws, statuses)
                if outcome_ok(status, raw, ability_id=link.ability_id, ability_name=link.name or '',
                              tactic=getattr(link, 'tactic', ''), command=getattr(link, 'command', ''))
            ]
            if succeeded:
                for s_raw in succeeded:
                    accumulated_outputs.append(s_raw[:1000])
                accumulated_outputs = accumulated_outputs[-6:]
            combined_evidence = '\n---\n'.join(accumulated_outputs)
            check = _objective_check(llm, objective, combined_evidence) if succeeded else None
            if check is not None:
                # The objective may name the words the output must show (memuat "..."). Checked against accumulated
                # successful outputs so multi-step objectives can be verified across steps.
                mode, phrases = required_phrases(objective)
                check['required_shown'] = phrases_shown(mode, phrases, combined_evidence)
                check['verified'] = bool(check['verified'] and check['required_shown'])
            for link, link_id, status, output, raw in zip(batch, link_ids, statuses, outputs, raws):
                record_check = check if status == OK_STATUS else None
                _log(steps, step, link, {**choice_base, 'tactic': link.tactic}, status, output, link_id=link_id,
                     check=record_check, audit_chain=audit_chain)
                # Pass the RAW step output to HexStrike (not the 300-char `output` summary logged above):
                # hash lines are often preceded by a banner that would otherwise push them past the cut.
                if hexstrike is not None and status in (OK_STATUS, '1') and raw:
                    hexstrike.process_step(raw, path_id)
            log(f'step {step}: ' + '; '.join(f'[{link.tactic}] {link.name or link.ability_id} -> {status}'
                                              for link, status in zip(batch, statuses)))
            human = [status for status in statuses if status in HUMAN_STATUSES]
            if experience_recorder is not None:
                # The run ends here when the objective is shown, a human status stops it, or this was the verify step.
                objective_now = bool(check and check['verified'])
                ends_run = objective_now or bool(human) or verifying
                next_links_for_exp = [] if ends_run else shortlist(
                    memory.mask(offered_links(client.get_all_candidates(op_id, paw), frozenset(blocked),
                                             tactic_whitelist=tactic_whitelist, curated_ids=curated_ids,
                                             agent_privilege=agent_privilege)),
                    objective, plan, SHORTLIST_SIZE, history_text=memory.history_text(),
                )
                experience_recorder.close_batch(
                    list(zip(statuses, facts_gained)), next_links=next_links_for_exp, next_tick=step + 1,
                    done=ends_run, objective_reached=objective_now,
                )
            if human:
                summary['stop'] = f'link status {human[0]}'
                break
            if fact_threshold is not None and len(memory.facts) >= fact_threshold:
                # A probe pass: stop once it has found enough to write an informed plan from, rather than
                # using its whole step budget. Not a failure -- the caller reads summary['facts'] next.
                summary['stop'] = 'probe_fact_threshold'
                break
            summary['failures'] += sum(1 for status in statuses if status != OK_STATUS)
            if verifying:
                # The check step did not show the objective: stop instead of acting on an unproven claim.
                verify_ok = bool(check and check['verified'])
                if verify_ok:
                    summary['objective_reached'] = True
                    summary['evidence'] = check['evidence']
                    summary['stop'] = 'objective_reached'
                else:
                    summary['stop'] = 'objective_unverified'
                break
            if not succeeded:
                consecutive += 1
                if consecutive >= max_failures:
                    summary['stop'] = f'{max_failures} batches failed in a row (last status {statuses[-1]})'
                    break
                continue
            consecutive = 0
            step_objective_reached = bool(check and check['verified'])
            if not step_objective_reached and objective == DEFAULT_MISSION and milestones.m4_impact:
                step_objective_reached = True
                check = {'done': True, 'verified': True, 'evidence': milestones.m4_evidence,
                         'reason': 'M4_impact verified'}
            if step_objective_reached:
                summary['objective_reached'] = True
                summary['evidence'] = check['evidence']
                summary['stop'] = 'objective_reached'
            if step_objective_reached:
                break
            if check and check['done']:
                # The planner claims the objective, but the output does not show it. The next step may only check.
                pending_check = True
                summary['unverified_claims'] += 1
        else:
            summary['stop'] = 'budget_used'
    if experience_recorder is not None:
        experience_recorder.flush()
    m_sum = milestones.summary()
    summary['facts'] = sorted(memory.facts)
    summary['milestones'] = m_sum['flags']
    summary['highest_milestone'] = m_sum['highest']
    summary['milestone_score'] = m_sum['score']
    summary['audit_head_hash'] = audit_chain.head
    summary['blocked_counts'] = dict(blocked_counts)
    _finish(run_dir, summary)
    return summary

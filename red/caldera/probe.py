"""Probe pass: a short, recon-only run before the real plan is written.

Caldera + ATT&CK abilities are behaviour emulation, not a CVE scanner: there is no explicit
"list the vulnerabilities" step. The probe stands in for it. It runs a few discovery/collection
steps against the live target first, and the facts it finds (hosts, users, credentials, shares,
...) are what the Coordinator plan is grounded in afterwards -- see planner.build_plan_prompt's
``facts`` argument -- instead of the plan being written blind from the objective text alone.

Used the same way before a single-path run and before a parallel run: run_probe() first, then
pass its facts into build_plan_prompt() for the real plan, and into seed_facts= (single-path) or
the SharedMemoryHub (parallel, every path's first step already reads the hub) so execution starts
already knowing them.
"""
from red.caldera.agent_loop import run_agentic
from red.caldera.mcp_server import TACTIC_DOMAINS

PROBE_TACTICS = TACTIC_DOMAINS['recon']
PROBE_PLAN = ['Explore the target: discover hosts, services, users and credentials.']
PROBE_MAX_STEPS = 8
PROBE_FACT_THRESHOLD = 3


def run_probe(client, llm, objective, paw, lab_hosts, run_dir, stop_file, curated_ids=None,
              agent_privilege=None, rl_chooser=None, experience_recorder=None, llm_api=None,
              max_steps=PROBE_MAX_STEPS, fact_threshold=PROBE_FACT_THRESHOLD, ability_memory=None, log=print):
    """Run a short recon-only pass. Returns (facts, summary).

    facts   : list of (kind, value) tuples found during the probe.
    summary : the probe's own run summary (steps_sent, stop reason, ...), saved under run_dir
              like any other run -- its stop is normally 'probe_fact_threshold' (found enough)
              or 'budget_used' (hit max_steps first; the target may just be quiet/slow).
    """
    log(f'[probe] exploring first (up to {max_steps} steps, stop at {fact_threshold} new facts)...')
    summary = run_agentic(
        client, llm, objective, paw, lab_hosts, run_dir, stop_file, max_steps,
        tactic_whitelist=PROBE_TACTICS, plan=list(PROBE_PLAN), curated_ids=curated_ids,
        agent_privilege=agent_privilege, rl_chooser=rl_chooser, fact_threshold=fact_threshold,
        experience_recorder=experience_recorder, llm_api=llm_api, ability_memory=ability_memory, log=log,
    )
    facts = [tuple(f) for f in summary.get('facts', [])]
    log(f'[probe] done: {summary.get("steps_sent", 0)} steps sent, {len(facts)} facts known, '
        f'stop={summary.get("stop")}')
    return facts, summary

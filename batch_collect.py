"""Non-interactive batch data collection: start it once, it runs N sessions back to back with
zero human approval per session -- no "press g, press mode, press path, press agent, press 1,
press y" for every single session.

Reuses run_menu.py's own non-interactive core functions (run_single_session,
run_parallel_session) -- the same probe-then-plan, privilege filter, Layer 3 cascade, and
experience-pool merging the interactive menu uses. Nothing here is a reimplementation: a fix
applied to that logic is automatically picked up here too, same as validate_fix.py already does
for a single hardcoded run (this generalizes that pattern to many, rotating objectives).

Usage (from the RED_AGENT folder, with CALDERA_URL/CALDERA_API_KEY set and Ollama running):
    python batch_collect.py --sessions 10                   # parallel, RL+LLM, default objectives
    python batch_collect.py --sessions 5 --single            # single-path (timing baseline only)
    python batch_collect.py --sessions 3 --objective "..."   # one fixed objective every session
    python batch_collect.py --sessions 10 --llm-only         # no RL chooser, LLM decides every step
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Rotated across sessions when --objective is not given. Each nudges toward tactics the real runs
# so far have under-explored (see the 2026-12-15 tactic-tally audit: credential-access was tried
# 172 times, lateral-movement/defense-evasion/collection/initial-access/exfiltration 0 times).
DEFAULT_OBJECTIVES = [
    "Enumerate the lab network and identify the current user's privilege level, then escalate "
    "privileges if not already Administrator/SYSTEM, and dump any credentials or password hashes "
    "available once elevated.",
    "Discover the hosts on the lab network, escalate privileges where possible, extract "
    "credentials, and move laterally to another host using them.",
    "Map the lab network, identify any exposed shares or services, and extract any credentials "
    "or sensitive data reachable from the current host.",
    "Disable or bypass antivirus/EDR protections on the target host, then attempt to dump "
    "credentials that were previously blocked.",
]


def _pick_agent(client):
    """Auto-pick the live Caldera agent -- same fallback as validate_fix.py's pick_agent()."""
    from red import config as C
    agents = client.list_agents()
    if not agents:
        sys.exit('No agents on the Caldera server. Deploy an agent on the VM first.')
    paw = C.CALDERA_PAW
    if paw:
        match = next((a for a in agents if a.get('paw') == paw), None)
        if match:
            return match
    return next((a for a in agents if a.get('status') == 'alive'), None) or agents[0]


def main():
    parser = argparse.ArgumentParser(description='Non-interactive batch Caldera data collection.')
    parser.add_argument('--sessions', type=int, default=10, help='how many sessions to run (default 10)')
    parser.add_argument('--single', action='store_true',
                        help='single-path instead of parallel -- a timing baseline only, see '
                             'red/caldera/probe.py; parallel is the standing default')
    parser.add_argument('--llm-only', action='store_true', help='no RL chooser; LLM decides every step')
    parser.add_argument('--objective', help='one fixed objective for every session, instead of rotating the defaults')
    parser.add_argument('--fixed-mission', action='store_true',
                        help='use the fixed observation-driven mission (DEFAULT_MISSION) for every session')
    parser.add_argument('--sleep', type=float, default=5.0, help='seconds to wait between sessions (default 5)')
    args = parser.parse_args()

    import run_menu
    from red import config as C
    from red.caldera.client import CalderaClient
    from red.llm import make_llm, make_llm_api

    if not C.CALDERA_URL or not C.CALDERA_API_KEY:
        sys.exit('Set CALDERA_URL and CALDERA_API_KEY in the environment first.')
    if not run_menu.check_ollama():
        sys.exit('Ollama or the model is not ready. Check with run_menu.py option o.')

    make_rl_chooser = None
    if not args.llm_only:
        make_rl_chooser = run_menu._load_rl_chooser
        if make_rl_chooser() is None:   # probes once: load failure falls back to LLM-only for every session
            print('RL checkpoint/gate lock not available; continuing LLM-only for all sessions.')
            make_rl_chooser = None

    client = CalderaClient()
    agent = _pick_agent(client)
    print(f"Agent: paw={agent.get('paw')}  host={agent.get('host')}  privilege={agent.get('privilege')}")
    print(f"Mode: {'single-path' if args.single else 'parallel (Recon/Pivot/Impact)'}, "
          f"{'LLM-only' if make_rl_chooser is None else 'RL+LLM'}")

    from red.caldera.mission import DEFAULT_MISSION

    reached = failed = 0
    for i in range(args.sessions):
        objective = (DEFAULT_MISSION if args.fixed_mission
                     else args.objective or DEFAULT_OBJECTIVES[i % len(DEFAULT_OBJECTIVES)])
        label = f'batch{i}_' + datetime.now().strftime('%Y%m%d-%H%M%S')
        print(f'\n=== session {i + 1}/{args.sessions} ({label}) ===')
        print(f'objective: {objective}')
        try:
            if args.single:
                summary = run_menu.run_single_session(
                    client, C, agent, objective, use_rl=make_rl_chooser is not None,
                    rl_chooser=(make_rl_chooser() if make_rl_chooser else None),
                    record_experience=True, run_label=label,
                )
                if summary.get('objective_reached'):
                    reached += 1
            else:
                agents = [agent, agent, agent]
                result = run_menu.run_parallel_session(
                    client, C, agents, objective, make_llm(), make_llm_api(),
                    make_rl_chooser=make_rl_chooser, run_label=label,
                )
                if result['winner'] is not None:
                    reached += 1
        except Exception as exc:   # one bad session must not stop the rest of the batch
            failed += 1
            print(f'session {i + 1} failed: {type(exc).__name__}: {exc}')
        if i + 1 < args.sessions:
            time.sleep(args.sleep)

    print(f'\nDone: {args.sessions} sessions, {reached} reached the objective, {failed} errored.')
    print('Merged pool: runs/experience_merged.npz (use menu h, or retrain.py directly, to fine-tune from it).')


if __name__ == '__main__':
    main()

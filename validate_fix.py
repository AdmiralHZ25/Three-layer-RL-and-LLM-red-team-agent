"""Validate the _sendable_verdict early-stop fix (commit 1a347ae).

Run from RED_AGENT/ with Caldera env vars set:
  CALDERA_URL, CALDERA_API_KEY must be set.
  CALDERA_PAW / CALDERA_LAB_HOSTS are optional (auto-detected from first alive agent).
  RED_LLM_NO_THINK=1 for qwen3-red.

Pass criteria (printed at the end):
  steps_sent > 12
  stop != "3 steps rejected by Acceptance Gate in a row"
  (and no ScopeViolation crash)
"""
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CKPT_DIR = ROOT / 'checkpoints'
GENERAL_CKPT = (CKPT_DIR / 'general_v2_seed42_ep500.pt'
                if (CKPT_DIR / 'general_v2_seed42_ep500.pt').exists()
                else CKPT_DIR / 'hierarchical_stage0_ep500.pt')
HIERARCHICAL_CKPTS = {
    'recon':   CKPT_DIR / 'hierarchical_stage0_ep500.pt',
    'advance': CKPT_DIR / 'hierarchical_stage1_ep500.pt',
    'impact':  CKPT_DIR / 'hierarchical_stage2_ep500.pt',
}
GATE_LOCK = ROOT / 'configs' / 'gate_lock_2026-11-18.json'
RUN_ROOT = ROOT / 'runs' / 'caldera'

OBJECTIVE = (
    'Find a privilege-escalation weakness on the Windows host and exploit it '
    'to gain administrator.'
)
MAX_STEPS = 15   # give the agent more room than the default 10


def load_rl_chooser():
    if not GENERAL_CKPT.exists():
        sys.exit(f'Checkpoint not found: {GENERAL_CKPT}')
    if not GATE_LOCK.exists():
        sys.exit(f'Gate lock not found: {GATE_LOCK}')
    from red.agents.rl import MultiHeadDDQNAgent
    from red.caldera.choosers import MultiRlChooser, read_gate_lock
    agents = {'general': MultiHeadDDQNAgent.load(GENERAL_CKPT)}
    for stage, ckpt in HIERARCHICAL_CKPTS.items():
        if ckpt.exists():
            agents[stage] = MultiHeadDDQNAgent.load(ckpt)
    for a in agents.values():
        a.online.eval()
    theta, delta = read_gate_lock(GATE_LOCK)
    print(f'Multi-RL loaded: {", ".join(sorted(agents))}. Gate: tau>={theta}, sigma<={delta}.')
    return MultiRlChooser(agents, theta, delta)


def pick_agent(client):
    from red import config as C
    agents = client.list_agents()
    if not agents:
        sys.exit('No agents on the Caldera server. Deploy an agent on the VM first.')
    print('Agents on server:')
    for a in agents:
        print(f"  paw={a.get('paw')}  host={a.get('host')}  status={a.get('status')}")
    # Prefer the env-pinned PAW, else the first alive agent
    paw = C.CALDERA_PAW
    if paw:
        match = next((a for a in agents if a.get('paw') == paw), None)
        if match:
            print(f'Using CALDERA_PAW={paw} (host: {match.get("host")})')
            return match
        print(f'Warning: CALDERA_PAW={paw} not found on server, falling back to first alive agent.')
    alive = next((a for a in agents if a.get('status') == 'alive'), None) or agents[0]
    print(f'Using agent paw={alive.get("paw")}  host={alive.get("host")}')
    return alive


def main():
    from red import config as C
    from red.caldera.client import CalderaClient, CalderaError
    from red.caldera.agent_loop import run_agentic
    from red.caldera.scope import ScopeViolation
    from red.llm import make_llm

    if not C.CALDERA_URL or not C.CALDERA_API_KEY:
        sys.exit('Set CALDERA_URL and CALDERA_API_KEY in the environment first.')

    print('=== validate_fix.py: post-commit 1a347ae validation ===')
    print(f'Objective : {OBJECTIVE}')
    print(f'Max steps : {MAX_STEPS}')

    rl_chooser = load_rl_chooser()
    llm = make_llm()

    client = CalderaClient()
    try:
        agent = pick_agent(client)
    except CalderaError as exc:
        sys.exit(f'Caldera error: {exc}')

    paw = agent['paw']
    host = agent['host']
    C.CALDERA_PAW = paw
    C.CALDERA_LAB_HOSTS = (host,)
    client.check_paw(paw)

    run_dir = RUN_ROOT / f'validate_{datetime.now():%Y%m%d-%H%M%S}'
    print(f'\nStarting run → {run_dir}')
    print('Each step is printed below.\n')

    try:
        summary = run_agentic(
            client, llm, OBJECTIVE, paw, (host,), run_dir,
            stop_file=RUN_ROOT / 'STOP',
            max_steps=MAX_STEPS,
            max_seconds=C.CALDERA_RUN_MAX_SECONDS,
            max_failures=C.CALDERA_MAX_CONSECUTIVE_FAILURES,
            rl_chooser=rl_chooser,
        )
    except (CalderaError, ScopeViolation, ValueError) as exc:
        sys.exit(f'Run error: {exc}')

    print('\n--- summary ---')
    print(json.dumps(summary, indent=2, default=str))

    # Validation criteria
    steps_sent = summary.get('steps_sent', 0)
    stop = summary.get('stop', '')
    bad_stop = 'rejected by Acceptance Gate in a row'
    ok_steps = steps_sent > 12
    ok_stop = bad_stop not in stop
    print('\n=== VALIDATION ===')
    print(f'steps_sent={steps_sent}  >12 → {"PASS" if ok_steps else "FAIL"}')
    print(f'stop="{stop}"  not-rejection-loop → {"PASS" if ok_stop else "FAIL"}')
    if ok_steps and ok_stop:
        print('RESULT: PASS — fix validated.')
    else:
        print('RESULT: FAIL — fix did not fully resolve the early stop.')
        if not ok_steps:
            print('  Hint: steps_sent is still low; check if candidates are being rejected (see steps.jsonl).')
        if not ok_stop:
            print('  Hint: rejection loop still triggers; check link.target vs own_hosts in steps.jsonl.')


if __name__ == '__main__':
    main()

"""RED_AGENT evaluation menu: RL > Confidence Gate > LLM, validation seeds only.

Run from this folder:  python run_menu.py
No dashboard and no training. Caldera options: k (read-only check), p (plan one step, nothing sent),
g (the RED agent chooses each step itself, inside the scope you set).
Test-split seeds (40000-40499) are refused.
"""
import csv
import json
import os
import statistics
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CKPT_DIR = ROOT / 'checkpoints'
CALDERA_ROOT = ROOT / 'caldera'

# Build curated ability index once at startup from local YAML files.
# Only Windows + standard ATT&CK red-team tactics — filters out noise from Caldera plugins.
_CURATED_IDS = None
try:
    from red.caldera.action_scope import build_curated_ids
    _CURATED_IDS = build_curated_ids(CALDERA_ROOT)
    if _CURATED_IDS:
        pass  # logged later when menu starts
except Exception:
    pass
# general_v2_seed42_ep500.pt: trained with 20-dim features (current ATT&CK encoding).
# Falls back to hierarchical_stage0_ep500.pt if the new checkpoint does not exist yet.
# Auto-pick: prefer the latest fine-tuned checkpoint (general_seed42_ftN.pt), fall back to base.
_ft_ckpts = sorted(CKPT_DIR.glob('general_seed42_ft*.pt'))
GENERAL_CKPT = (_ft_ckpts[-1] if _ft_ckpts
                else CKPT_DIR / 'general_v2_seed42_ep500.pt'
                if (CKPT_DIR / 'general_v2_seed42_ep500.pt').exists()
                else CKPT_DIR / 'hierarchical_stage0_ep500.pt')
SPECIALIST_CKPTS = {stage: CKPT_DIR / f'{stage}.pt' for stage in ('recon', 'advance', 'impact')}
# Hierarchical staged specialists trained 2026-11-30 (stage0=recon, stage1=advance, stage2=impact).
HIERARCHICAL_CKPTS = {
    'recon':   CKPT_DIR / 'hierarchical_stage0_ep500.pt',
    'advance': CKPT_DIR / 'hierarchical_stage1_ep500.pt',
    'impact':  CKPT_DIR / 'hierarchical_stage2_ep500.pt',
}
GATE_LOCK = ROOT / 'configs' / 'gate_lock_2026-11-18.json'
PROTOCOL = ROOT / 'configs' / 'protocol_2026-11-12.json'
RUNS = ROOT / 'runs' / 'pipeline_eval'
QUICK_SEEDS = '30000-30009'   # quick validation subset; kept out of the menu text on purpose

MENU = """
==================================================
  RED AGENT
  Type one letter, then Enter.
==================================================

  SIMULATION  (CybORG CAGE-4, no VM contact)
    a  RL only                    (general baseline)
    b  RL + local LLM             (general baseline + Ollama)
    c  LLM only                   (Ollama, no RL)
    f  Multi-stage RL + LLM       (old 3-specialist pipeline: recon/advance/impact)
    i  Hierarchical RL + LLM      (new staged specialists, 500 ep, 2026-11-30)
    m  Multi-Worker RL + LLM      (Path-Parallel + Harness on CAGE-4)
    x  Custom run

  CALDERA EMULATION  (lab VM only, Caldera server must be running)
    g  Autonomous attack: RED agent picks each action itself (previous tactic-partitioned parallel)
    p  Multi-Worker Kill-Chain Agent
    h  Fine-tune RL from recorded Caldera experience

  CHECK
    u  Thesis Studio Web UI (Orchestration + Trace on :8500)
    k  Check server and list agents (read-only)
    r  Results summary
    s  Check installation
    o  Check Ollama (local LLM)
    q  Quit
"""

NOT_READY = {
    'd': 'API LLM is not wired yet. Needed: an API provider, a client in red/llm, and your '
         'approval before any briefing is sent to an external service.',
    'e': 'On-prem to API assistance is not wired yet. Same requirements as option d.',
}


def check_install():
    ok = True
    print(f'Python {sys.version.split()[0]}')
    if sys.version_info < (3, 10):
        ok = False
        print('  [FAIL] Python 3.10 or newer is required')
    files = (('general checkpoint', GENERAL_CKPT), ('gate lock', GATE_LOCK), ('seed protocol', PROTOCOL),
             ('CybORG', ROOT / 'third_party' / 'cyborg' / 'CybORG' / '__init__.py'))
    for label, path in files:
        found = path.exists()
        ok &= found
        print(f"  [{'OK' if found else 'MISSING'}] {label}: {path.relative_to(ROOT)}")
    for mod in ('numpy', 'torch'):
        try:
            __import__(mod)
            print(f'  [OK] {mod}')
        except ImportError:
            ok = False
            print(f'  [MISSING] {mod} (run: pip install -r requirements.txt)')
    try:
        import red.evaluation.pipeline_eval  # noqa: F401
        print('  [OK] evaluation module imports')
    except Exception as exc:  # show the real reason to the user
        ok = False
        print(f'  [FAIL] evaluation module: {type(exc).__name__}: {exc}')
    print('Ready to run.' if ok else 'Not ready yet. Fix the items above first.')
    return ok


def ollama_endpoint():
    """The same address the LLM client uses (red/llm/factory.py): RED_LLM_ENDPOINT, else this PC."""
    from red import config as C
    return (C.LLM_ENDPOINT or 'http://127.0.0.1:11434').split('/v1')[0].rstrip('/')


def check_ollama():
    from red import config as C
    endpoint = ollama_endpoint()
    model = C.LLM_MODEL
    try:
        with urllib.request.urlopen(endpoint + '/api/tags', timeout=5) as r:
            names = [m['name'] for m in json.load(r).get('models', [])]
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f'Ollama is not reachable at {endpoint}: {exc}')
        return False
    has_model = any(n == model or (':' not in model and n.split(':')[0] == model) for n in names)
    print(f"Ollama OK at {endpoint}. Model {model}: {'found' if has_model else 'NOT FOUND'}")
    return has_model


def run_eval(seeds, use_llm, tag, specialists=False, llm_only=False, ckpts_dict=None):
    if use_llm and not check_ollama():
        print('LLM run cancelled: Ollama or the model is not ready.')
        return
    checkpoints = [f'general={GENERAL_CKPT}']
    if specialists:
        source = ckpts_dict if ckpts_dict is not None else SPECIALIST_CKPTS
        missing = [str(p.relative_to(ROOT)) for p in source.values() if not p.exists()]
        if missing:
            print('Multi-RL needs these trained checkpoints, which are missing: ' + ', '.join(missing))
            return
        checkpoints += [f'{stage}={path}' for stage, path in source.items()]
    from red.evaluation import pipeline_eval as pe
    out = RUNS / f'{tag}_{datetime.now():%Y%m%d-%H%M%S}'
    argv = []
    for item in checkpoints:
        argv += ['--checkpoint', item]
    argv += ['--seeds', seeds, '--output-dir', str(out), '--gate-lock', str(GATE_LOCK), '--protocol', str(PROTOCOL)]
    if use_llm:
        argv += ['--llm', 'ollama']
    if llm_only:
        argv += ['--llm-only']
    print(f'Output folder: {out}')
    try:
        pe.main(argv)
    except SystemExit as exc:  # pipeline_eval stops with a message, e.g. a test-split seed was refused
        print(f'Stopped: {exc.code}')
        return
    print('Done. Open option r for the results summary.')


def custom():
    seeds = input('Seeds (e.g. 30000-30009 or 30000,30005; Enter = quick subset): ').strip() or QUICK_SEEDS
    use_llm = input('Use the on-prem LLM? (y/n, Enter = n): ').strip().lower() == 'y'
    tag = ''.join(c for c in (input('Run name (Enter = custom): ').strip() or 'custom') if c.isalnum() or c in '-_')
    run_eval(seeds, use_llm, tag or 'custom')


def mean_time_to_impact(csv_path):
    values = []
    with open(csv_path, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row['impact_success'] == '1' and row.get('time_to_impact'):
                values.append(float(row['time_to_impact']))
    return statistics.mean(values) if values else None


def median_llm_latency(decisions_path):
    latencies = []
    if decisions_path.exists():
        with open(decisions_path, encoding='utf-8') as f:
            for line in f:
                for call in json.loads(line).get('llm_calls', []):
                    latencies.append(call['latency_s'])
    return statistics.median(latencies) if latencies else None


def fmt(value, spec):
    return '-' if value is None else format(value, spec)


def summary():
    files = sorted(RUNS.glob('*/evaluation_summary.json'))
    if not files:
        print('No results yet in runs/pipeline_eval.')
        return
    print(f"{'run':<42}{'eps':>5}{'impact%':>9}{'TTI':>7}{'LLM%':>7}{'LLM s':>8}  restr/foot/priv")
    for f in files:
        s = json.loads(f.read_text(encoding='utf-8'))
        run = f.parent
        episodes = s['episodes'] or 1
        by_source = s.get('decisions_by_source', {})
        total = sum(by_source.values()) or 1
        tti = mean_time_to_impact(run / 'evaluation_metrics.csv')
        latency = median_llm_latency(run / 'decisions.jsonl')
        print(f"{run.name:<42}{s['episodes']:>5}{100 * s['impact_success'] / episodes:>9.1f}"
              f"{fmt(tti, '.1f'):>7}{100 * by_source.get('llm', 0) / total:>7.1f}{fmt(latency, '.2f'):>8}"
              f"  {s['restricted']}/{s['foothold']}/{s['privilege']}")
    print('impact% = impact success rate. TTI = mean time-to-impact in ticks, over episodes with impact.')
    print('LLM% = share of decisions made by the LLM. LLM s = median LLM latency in seconds.')
    print('restr/foot/priv = number of episodes that reached each stage.')


ACTIONS = {
    'a': lambda: run_eval(QUICK_SEEDS, False, 'rl_only'),
    'b': lambda: run_eval(QUICK_SEEDS, True, 'rl_llm_onprem'),
    'c': lambda: run_eval(QUICK_SEEDS, True, 'llm_only', llm_only=True),
    'f': lambda: run_eval(QUICK_SEEDS, True, 'multi_rl_llm', specialists=True),
    'i': lambda: run_eval(QUICK_SEEDS, True, 'hierarchical_rl_llm', specialists=True, ckpts_dict=HIERARCHICAL_CKPTS),
    'm': lambda: run_cage4_multiworker_menu(),
    'r': summary,
    's': check_install,
    'o': check_ollama,
    'x': custom,
    'k': lambda: caldera_check(),
    'g': lambda: caldera_run(),
    'p': lambda: caldera_run_stage_pipelined(),
    'h': lambda: caldera_retrain(),
    'u': lambda: launch_studio_ui(),
}


CALDERA_REQUIRED = ('CALDERA_URL', 'CALDERA_API_KEY', 'CALDERA_PAW', 'CALDERA_LAB_HOSTS')


def caldera_settings_status():
    """Print the Caldera settings (the API key value is never printed). Returns the names that are not set."""
    from red import config as C
    print(f'  CALDERA_URL                    {C.CALDERA_URL}')
    print(f"  CALDERA_API_KEY                {'set' if C.CALDERA_API_KEY else 'NOT SET'} (value is never shown)")
    print(f"  CALDERA_PAW                    {C.CALDERA_PAW or 'NOT SET'}")
    print(f"  CALDERA_LAB_HOSTS              {', '.join(C.CALDERA_LAB_HOSTS) or 'NOT SET'}")
    ids = (C.CALDERA_ADVERSARY_ID, C.CALDERA_PLANNER_ID, C.CALDERA_SOURCE_ID)
    print(f"  adversary / planner / source   {'all set' if all(ids) else 'some empty (ad-hoc)'}")
    values = {'CALDERA_URL': C.CALDERA_URL, 'CALDERA_API_KEY': C.CALDERA_API_KEY, 'CALDERA_PAW': C.CALDERA_PAW,
              'CALDERA_LAB_HOSTS': C.CALDERA_LAB_HOSTS}
    return [name for name in CALDERA_REQUIRED if not values[name]]


def caldera_check():
    """Read-only: settings, the agents Caldera lists, and whether CALDERA_PAW passes the lab-host check."""
    from red import config as C
    from red.caldera.client import CalderaClient, CalderaError
    print('Caldera settings:')
    caldera_settings_status()
    if not C.CALDERA_API_KEY:
        print('Set CALDERA_API_KEY first. Nothing was contacted.')
        return
    client = CalderaClient()
    try:
        agents = client.list_agents()
    except CalderaError as exc:
        print(f'Caldera did not answer: {exc}')
        return
    print(f'Agents on the server: {len(agents)}')
    for a in agents:
        mark = '   <- CALDERA_PAW' if a.get('paw') == C.CALDERA_PAW else ''
        print(f"  paw={a.get('paw')}  host={a.get('host')}  platform={a.get('platform')}{mark}")
    if C.CALDERA_PAW:
        try:
            client.check_paw(C.CALDERA_PAW)
            print('CALDERA_PAW passes the lab-host check.')
        except CalderaError as exc:
            print(f'CALDERA_PAW check failed: {exc}')


def _choose_agent(client):
    """Step 1: list the agents on the server and let the operator pick one. Returns the agent or None."""
    print('\nStep 1: select an agent.')
    agents = client.list_agents()
    if not agents:
        print('No agents on the server. Deploy an agent on the VM first (use the deploy command in the Caldera GUI).')
        return None
    for i, a in enumerate(agents, 1):
        print(f"  {i:>2}. {a.get('host')}   platform={a.get('platform')}   status={a.get('status')}   "
              f"trusted={a.get('trusted')}   privilege={a.get('privilege')}")
    text = input('Agent number (Enter = cancel): ').strip()
    if not text:
        return None
    if not (text.isdigit() and 1 <= int(text) <= len(agents)):
        print('Number not in the list.')
        return None
    agent = agents[int(text) - 1]
    if not agent.get('paw'):
        print('This agent has no paw. Choose a different agent.')
        return None
    if agent.get('status') != 'alive':
        print('Warning: this agent is not alive. The operation will wait until the agent is live.')
    return agent


def _ask_objective():
    """Ask for the objective in words. Enter = fixed observation-driven mission (DEFAULT_MISSION)."""
    from red.caldera.mission import DEFAULT_MISSION
    print('\nMission objective (Enter = Fixed Observation-Driven Mission, recommended):')
    print(f'  Default: {DEFAULT_MISSION}')
    text = input('Custom objective (or Enter for default): ').strip()
    return text or DEFAULT_MISSION


def _agent_is_trusted(agent) -> bool:
    """True when Caldera considers this agent trusted/live (supports both Caldera 5.x `trusted` and legacy `status`)."""
    if not isinstance(agent, dict):
        return False
    if 'trusted' in agent:
        return bool(agent.get('trusted'))
    return agent.get('status') == 'alive'


def _effective_lab_hosts(configured_hosts, agent) -> tuple:
    """Return configured lab hosts plus the verified agent's own hostname so IP-only LAB_HOSTS passes scope checks."""
    out = [h for h in (configured_hosts or ()) if h]
    seen = {h.lower() for h in out}
    host = (agent.get('host') or '').strip() if isinstance(agent, dict) else ''
    if host and host.lower() not in seen:
        out.append(host)
        seen.add(host.lower())
    return tuple(out)


def _auto_pick_lab_agent(client, C):
    """Pick the most recently seen TRUSTED agent matching CALDERA_LAB_HOSTS (preferring CALDERA_PAW if set)."""
    agents = client.list_agents()
    if not agents:
        return None
    lab = {h.lower() for h in C.CALDERA_LAB_HOSTS}

    def _in_lab(a):
        seen = [a.get('host') or ''] + list(a.get('host_ip_addrs') or [])
        return any(h.lower() in lab for h in seen if h)

    in_lab = [a for a in agents if a.get('paw') and _in_lab(a)]
    if not in_lab:
        return None
    trusted = [a for a in in_lab if _agent_is_trusted(a)]
    if C.CALDERA_PAW:
        match = next((a for a in in_lab if a.get('paw') == C.CALDERA_PAW), None)
        if match:
            if not _agent_is_trusted(match):
                print(
                    f"CALDERA_PAW={C.CALDERA_PAW} ({match.get('host')}) is UNTRUSTED on Caldera "
                    f"(last_seen={match.get('last_seen') or 'unknown'}). Deploy a live agent first."
                )
                return None
            return match
    if not trusted:
        paws = ', '.join(f"{a.get('paw')}(last_seen={a.get('last_seen') or '?'})" for a in in_lab)
        print(
            f"All {len(in_lab)} lab agent(s) on Caldera are UNTRUSTED/dead: {paws}. "
            "Caldera returns 0 abilities for untrusted agents — deploy a live Sandcat agent first."
        )
        return None
    # Pick the most recently seen trusted agent (never fall back to the oldest dead in_lab[0])
    trusted.sort(key=lambda a: (str(a.get('last_seen') or ''), str(a.get('paw') or '')), reverse=True)
    return trusted[0]


def _load_rl_chooser():
    """Load the multi-RL layer (general + stage specialists) and return a MultiRlChooser, or None if unavailable.

    The specialists (recon/advance/impact) are loaded when their checkpoints exist; general is required. The chooser
    routes among them per step (max-Q). Falls back to None (LLM-only) if general or the gate lock is missing."""
    if not GENERAL_CKPT.exists():
        print(f'Checkpoint not found: {GENERAL_CKPT.relative_to(ROOT)}. Falling back to LLM-only mode.')
        return None
    if not GATE_LOCK.exists():
        print(f'Gate lock not found: {GATE_LOCK.relative_to(ROOT)}. Falling back to LLM-only mode.')
        return None
    try:
        from red.agents.rl import MultiHeadDDQNAgent
        from red.caldera.choosers import MultiRlChooser, read_gate_lock
        agents = {'general': MultiHeadDDQNAgent.load(GENERAL_CKPT)}
        for stage, ckpt in HIERARCHICAL_CKPTS.items():
            if ckpt.exists():
                loaded = MultiHeadDDQNAgent.load(ckpt)
                if loaded.updates <= 0:
                    print(f'Skipping untrained specialist {stage!r} ({ckpt.name}: 0 updates); will fall back to general.')
                    continue
                agents[stage] = loaded
        for a in agents.values():
            a.online.eval()
        theta, delta = read_gate_lock(GATE_LOCK)
        print(f'Multi-RL loaded: {", ".join(sorted(agents))}. Gate: tau>={theta}, sigma<={delta}.')
        return MultiRlChooser(agents, theta, delta)
    except Exception as exc:
        print(f'RL agent failed to load: {exc}. Falling back to LLM-only mode.')
        return None


def _merge_into_experience_pool(new_paths, log=print):
    """Merge newly-saved experience.npz files into runs/experience_merged.npz. Thin wrapper over
    red.caldera.experience.merge_into_experience_pool (shared with batch_collect.py) kept under this
    name since every call site in this file already uses it."""
    from red.caldera.experience import merge_into_experience_pool
    merge_into_experience_pool(ROOT / 'runs' / 'experience_merged.npz', new_paths, log=log)


def _caldera_run_parallel(client, C, make_rl_chooser=None):
    """3 parallel paths with tactic-domain partition (Recon / Advance / Impact).

    Each path gets its own Caldera agent (paw) so their operations do not conflict.
    All 3 paths share one stop_file: whichever path first reaches the objective
    touches the file and the others stop at their next step.

    make_rl_chooser: callable() -> a fresh RlChooser per path, or None for LLM-only paths.
    Requires OLLAMA_NUM_PARALLEL=3 on the Ollama server for true parallel LLM inference.
    """
    from red.caldera.action_scope import FORBIDDEN_NAME_WORDS, FORBIDDEN_TACTICS
    from red.llm import make_llm, make_llm_api

    mode_label = f'RL + LLM — parallel (Recon/Advance/Impact)' if make_rl_chooser else f'LLM only — parallel (Recon/Advance/Impact)'
    print(f'\n=== PARALLEL PATHS: 3 concurrent paths ({mode_label}) ===')
    from red.caldera.mcp_server import TACTIC_DOMAINS
    print('Tactic domains:')
    for i, (label, name) in enumerate((('Recon', 'recon'), ('Advance', 'advance'), ('Impact', 'impact'))):
        print(f"  Path {i} ({label}) : {', '.join(sorted(TACTIC_DOMAINS[name]))}")
    print("  ('multiple'-tagged abilities are offered to no path; they belong to no category)")
    print('\nSelect the Caldera agent to use for all 3 paths:')
    agent = _choose_agent(client)
    if agent is None:
        print('Cancelled. Nothing sent.')
        return
    agents = [agent, agent, agent]

    # Validate the chosen agent against CALDERA_LAB_HOSTS from the environment (never overwrite the allow-list).
    from red import config as _rc_cfg
    _rc_cfg.CALDERA_PAW = agent['paw']
    client.check_paw(agent['paw'])

    objective = _ask_objective()
    if objective is None:
        print('Cancelled. Nothing sent.')
        return

    llm = make_llm()
    llm_api = make_llm_api()   # Layer 3 cascade fallback; None (off) unless RED_LLM_API_KEY/_MODEL are set
    stop_file = ROOT / 'runs' / 'caldera' / 'STOP'

    print('\nSummary')
    for i, (agent, domain) in enumerate(zip(agents, ('Recon', 'Advance', 'Impact'))):
        print(f"  path {i} ({domain:<6}) : {agent['host']}   (paw {agent['paw']})")
    print(f'  objective : {objective}')
    print(f'  mode      : {mode_label}')
    priv = agents[0].get('privilege')
    print(f"  privilege : {priv or 'unknown'}" + ('  (Elevated-only abilities are hidden)' if priv != 'Elevated' else ''))
    print(f'  Layer 3   : {llm_api.model if llm_api else "off (RED_LLM_API_KEY/RED_LLM_API_MODEL not set)"}')
    print(f"  limits    : {C.CALDERA_RUN_MAX_STEPS} steps per path, {int(C.CALDERA_RUN_MAX_SECONDS)} seconds, "
          f'stop after {C.CALDERA_MAX_CONSECUTIVE_FAILURES} consecutive failures   (from config)')
    blocked_tactics = ', '.join(sorted(FORBIDDEN_TACTICS)) or 'none'
    blocked_words = ', '.join(FORBIDDEN_NAME_WORDS) or 'none'
    print(f"  scope     : blocked tactics: {blocked_tactics}; blocked name words: {blocked_words}")
    print(f"  stop file : create file {stop_file}")
    print('Paths run in parallel. First to reach the objective wins and stops the rest.')
    if input('Type 1 to run, Enter to cancel: ').strip() != '1':
        print('Cancelled. Nothing sent.')
        return
    use_mcp_server = input('Start MCP HTTP server for hub tools? (y = yes, Enter = no): ').strip().lower() == 'y'

    run_parallel_session(client, C, agents, objective, llm, llm_api, make_rl_chooser=make_rl_chooser,
                         use_mcp_server=use_mcp_server)


def _ability_memory(C):
    """The outcome memory shared by every run of this menu session: timeouts and empty outputs are kept in
    runs/caldera/ability_outcomes.json across runs (see red/caldera/ability_memory.py)."""
    from red.caldera.ability_memory import AbilityMemory
    return AbilityMemory(path=ROOT / 'runs' / 'caldera' / 'ability_outcomes.json', allow_domain=C.CALDERA_LAB_IS_DOMAIN)


def run_parallel_session(client, C, agents, objective, llm, llm_api, make_rl_chooser=None,
                         use_mcp_server=False, run_label='parallel', log=print):
    """The non-interactive core of a 3-path parallel run: probe, coordinator plan (grounded in the
    probe's facts), execute, merge experience into the pool. No input() calls -- callable from both
    the interactive menu (_caldera_run_parallel, above) and batch_collect.py with pre-resolved
    agents/objective/llm/llm_api, so the two never drift apart. Returns run_multi_agentic's result.

    agents: the 3-element list used by each path (same agent repeated 3x in the interactive menu;
    batch_collect.py does the same -- Caldera Phase 2 here is single-target, one live agent).
    """
    from red.caldera.client import CalderaClient
    from red.caldera.multi_agent import run_multi_agentic
    from red.caldera.mcp_server import SharedMemoryHub, DEFAULT_ASSIGNMENTS, serve_mcp
    from red.caldera.probe import run_probe
    from red.caldera.experience import CalderaExperienceRecorder
    from red.hexstrike import HexStrikeIntegration

    run_root = ROOT / 'runs' / 'caldera'
    stop_file = run_root / 'STOP'
    run_dir = run_root / (f'{run_label}_' + datetime.now().strftime('%Y%m%d-%H%M%S'))
    # Hard guardrail: lab_hosts comes strictly from CALDERA_LAB_HOSTS in the environment, never overwritten from the server.
    lab_hosts = tuple(C.CALDERA_LAB_HOSTS)
    if not lab_hosts:
        raise ValueError('CALDERA_LAB_HOSTS is empty: set allowed lab host names/IPs in the environment first')
    C.CALDERA_PAW = agents[0]['paw']
    client.check_paw(C.CALDERA_PAW)

    def make_client():
        return CalderaClient()

    # Remove a stale STOP file from a previous run before the probe's own loop checks it.
    if stop_file.exists():
        stop_file.unlink()

    ability_mem = _ability_memory(C)

    # Probe first: a short recon-only pass (Recon-domain abilities only, stops once it has found a
    # few new facts) grounds the coordinator plan in what is actually on the target, instead of
    # writing it blind from the objective text alone. See red.caldera.probe.
    probe_rl = make_rl_chooser() if make_rl_chooser else None
    probe_exp = CalderaExperienceRecorder(max_steps=C.CALDERA_RUN_MAX_STEPS, heads=5)
    # A sibling directory, not nested under run_dir: run_multi_agentic creates run_dir itself
    # (mkdir exist_ok=False) right before spawning the paths, so run_dir must not exist yet.
    probe_dir = run_dir.parent / (run_dir.name + '_probe')
    probe_facts, probe_summary = run_probe(
        make_client(), llm, objective, agents[0]['paw'], lab_hosts, probe_dir, stop_file,
        curated_ids=_CURATED_IDS, agent_privilege=agents[0].get('privilege'), rl_chooser=probe_rl,
        experience_recorder=probe_exp, llm_api=llm_api, ability_memory=ability_mem, log=log,
    )
    if probe_exp.transitions:
        probe_exp_path = probe_dir / 'experience.npz'
        probe_exp.save(probe_exp_path)
        _merge_into_experience_pool([probe_exp_path], log=log)

    # Build tasks: same objective for every path; each uses a different paw and tactic whitelist.
    tasks = [(objective, agent['paw']) for agent in agents]

    # Shared memory hub — created here so we can optionally start the FastMCP HTTP server on it
    # before the run begins (useful when an external LLM should call tools via MCP protocol), and
    # seeded with the probe's facts so every path's first step already knows them.
    hub = SharedMemoryHub()
    for kind, value in probe_facts:
        hub.write(kind, value, 0)
    if use_mcp_server:
        serve_mcp(hub)
        log('MCP server started at http://127.0.0.1:8765  (tools: shared_memory_read/write, '
            'set_stop_signal, get_stop_signal, list_tactic_domains)')

    # One experience recorder per path so RL can learn from all 3 paths.
    exp_recorders = [CalderaExperienceRecorder(max_steps=C.CALDERA_RUN_MAX_STEPS, heads=5)
                     for _ in range(len(tasks))]

    hexstrike = HexStrikeIntegration(hub=hub, lab_hosts=lab_hosts)

    log('\nStarting parallel paths. Steps from all paths are printed below.')
    result = run_multi_agentic(
        make_client=make_client,
        llm=llm,
        llm_api=llm_api,
        tasks=tasks,
        lab_hosts=lab_hosts,
        base_run_dir=run_dir,
        stop_file=stop_file,
        max_steps=C.CALDERA_RUN_MAX_STEPS,
        max_seconds=C.CALDERA_RUN_MAX_SECONDS,
        max_failures=C.CALDERA_MAX_CONSECUTIVE_FAILURES,
        make_rl_chooser=make_rl_chooser,
        tactic_assignments=list(DEFAULT_ASSIGNMENTS),
        path_stages=['recon', 'advance', 'impact'],   # path i = stage i: impact waits until advance is done
        ability_memory=ability_mem,
        hub=hub,
        experience_recorders=exp_recorders,
        curated_ids=_CURATED_IDS,
        hexstrike=hexstrike,
        agent_privilege=agents[0].get('privilege'),
        coordinator_plan_facts=probe_facts,
        log=log,
    )

    winner = result['winner']
    elapsed = result['elapsed_s']
    hub_final = result['hub']
    log(f'\nParallel run finished in {elapsed:.1f}s.')
    if winner is not None:
        w = result['summaries'][winner]
        domain = ('Recon', 'Advance', 'Impact')[winner]
        log(f'Winner: Path {winner} ({domain}) — evidence: {w.get("evidence")}')
    else:
        log('No path reached the objective.')
    for i, (s, domain) in enumerate(zip(result['summaries'], ('Recon', 'Advance', 'Impact'))):
        if s is None:
            continue
        status = 'REACHED' if s.get('objective_reached') else s.get('stop', 'unknown')
        ms = s.get('highest_milestone') or '-'
        log(f'  Path {i} ({domain:<7}): sent={s.get("steps_sent", 0)}  '
            f'RL={s.get("rl_actions", 0)}/LLM={s.get("llm_actions", 0)}/API={s.get("api_llm_actions", 0)}  '
            f'milestone={ms}  stop={status}')
        if s.get('error'):
            log(f'    ERROR: {s["error"]}')
    hub_status = hub_final.status()
    log(f'Logs: {run_dir}')
    log(f'Shared facts pool: {hub_status["facts_count"]} entries  '
        f'(winner path: {hub_status["winner"]})')

    # Save each path's experience and merge into the shared pool.
    new_files = []
    for i, rec in enumerate(exp_recorders):
        if rec.transitions:
            ep = run_dir / f'path_{i}' / 'experience.npz'
            rec.save(ep)
            new_files.append(ep)
            log(f'  Path {i} experience: {len(rec.transitions)} transitions → {ep.relative_to(ROOT)}')
    _merge_into_experience_pool(new_files, log=log)
    return result


def caldera_run():
    """Autonomous operation (menu g). Default = 1-step launch (Enter): auto-picks the alive lab agent, uses the
    fixed observation-driven mission (DEFAULT_MISSION), 3-Layer (RL + On-Prem LLM + API LLM), and 3-path parallel
    stage-locked execution with zero per-step approval. Type 'c' for custom options."""
    from red import config as C
    from red.caldera.action_scope import FORBIDDEN_NAME_WORDS, FORBIDDEN_TACTICS
    from red.caldera.client import CalderaClient, CalderaError
    from red.caldera.mission import DEFAULT_MISSION
    from red.caldera.run_plan import check_run_settings
    from red.caldera.scope import ScopeViolation
    from red.llm import make_llm, make_llm_api
    print('\n=== AUTONOMOUS OPERATION (3-Layer RL + On-Prem + API) ===')
    if not C.CALDERA_URL or not C.CALDERA_API_KEY or not C.CALDERA_LAB_HOSTS:
        print('Set CALDERA_URL, CALDERA_API_KEY, and CALDERA_LAB_HOSTS first in this terminal. Nothing contacted.')
        return
    try:
        check_run_settings(C.CALDERA_RUN_MAX_STEPS, C.CALDERA_RUN_MAX_SECONDS, C.CALDERA_MAX_CONSECUTIVE_FAILURES)
    except ValueError as exc:
        print(f'Config limits are invalid: {exc}. Nothing contacted.')
        return
    if not check_ollama():
        print('Cancelled: Ollama or the model is not ready. Check with option o.')
        return

    client = CalderaClient()
    try:
        auto_agent = _auto_pick_lab_agent(client, C)
        if auto_agent is None:
            print(f'No Caldera agent matches CALDERA_LAB_HOSTS={C.CALDERA_LAB_HOSTS}. Deploy/check agent first.')
            return
        llm_api = make_llm_api()
        print(f"  Target   : {auto_agent['host']} (paw={auto_agent['paw']}, priv={auto_agent.get('privilege') or 'unknown'})")
        print(f"  Mode     : 3-Layer Parallel (RL + {C.LLM_MODEL} + API={'ON: ' + llm_api.model if llm_api else 'off'})")
        print(f"  Mission  : Fixed observation-driven (auto sub-goals + milestones M1-M4)")
        print(f"  Stop     : create {ROOT / 'runs' / 'caldera' / 'STOP'} anytime")
        quick = input("Press Enter to START autonomously ('c' = custom options, 'q' = cancel): ").strip().lower()
        if quick == 'q':
            print('Cancelled. Nothing sent.')
            return
        if quick == '':
            C.CALDERA_PAW = auto_agent['paw']
            client.check_paw(auto_agent['paw'])
            make_rl_fn = _load_rl_chooser if _load_rl_chooser() is not None else None
            run_parallel_session(
                client, C, [auto_agent, auto_agent, auto_agent], DEFAULT_MISSION,
                make_llm(), llm_api, make_rl_chooser=make_rl_fn, use_mcp_server=False,
            )
            return

        print('\nAction selection mode:')
        print('  1. LLM only  — LLM plans and picks every step')
        print('  2. RL + LLM  — RL picks when confident, LLM fallback')
        mode_input = input('Mode (Enter = 2): ').strip() or '2'
        use_rl = mode_input == '2'
        rl_chooser = _load_rl_chooser() if use_rl else None
        if use_rl and rl_chooser is None:
            use_rl = False

        print('\nPaths:')
        print('  1. Single   — one sequential path')
        print('  3. Parallel — 3 concurrent paths: Recon / Advance / Impact tactic domains')
        paths_input = input('Paths (Enter = 3): ').strip() or '3'
        use_parallel = paths_input == '3'

        if use_parallel:
            make_rl_chooser_fn = _load_rl_chooser if use_rl else None
            _caldera_run_parallel(client, C, make_rl_chooser=make_rl_chooser_fn)
            return

        agent = _choose_agent(client)
        if agent is None:
            print('Cancelled. Nothing sent.')
            return
        objective = _ask_objective()
        run_root = ROOT / 'runs' / 'caldera'
        mode_label = 'RL + LLM (gate: RL picks first when confident)' if use_rl else f'LLM only ({C.LLM_MODEL})'
        print('\nSummary')
        print(f"  agent     : {agent['host']}   (paw {agent['paw']})")
        print(f'  objective : {objective}')
        print(f'  mode      : {mode_label}')
        priv = agent.get('privilege')
        print(f"  privilege : {priv or 'unknown'}" + ('  (Elevated-only abilities are hidden)' if priv != 'Elevated' else ''))
        print(f"  limits    : {C.CALDERA_RUN_MAX_STEPS} steps, {int(C.CALDERA_RUN_MAX_SECONDS)} seconds, "
              f'stop after {C.CALDERA_MAX_CONSECUTIVE_FAILURES} consecutive failures   (from config)')
        blocked_tactics = ', '.join(sorted(FORBIDDEN_TACTICS)) or 'none'
        blocked_words = ', '.join(FORBIDDEN_NAME_WORDS) or 'none'
        print(f"  scope     : blocked tactics: {blocked_tactics}; blocked name words: {blocked_words}")
        print(f"  stop file : create file {run_root / 'STOP'}")
        run_single_session(client, C, agent, objective, use_rl=use_rl, rl_chooser=rl_chooser,
                           record_experience=True)
    except (CalderaError, ScopeViolation, ValueError) as exc:
        print(f'Stopped: {exc}')
    except KeyboardInterrupt:
        print('\nInterrupted.')


def run_single_session(client, C, agent, objective, use_rl=False, rl_chooser=None,
                       record_experience=True, run_label=None, log=print):
    """The non-interactive core of a single-path run: probe, plan grounded in the probe's facts
    (via seed_facts), execute, merge experience into the pool, auto-retrain if RL was used. No
    input() calls -- callable from both the interactive menu (caldera_run, above) and
    batch_collect.py with a pre-resolved agent/objective, so the two never drift apart.

    This is a comparison-only timing baseline against the parallel architecture (see
    run_parallel_session) -- not an alternative mode the agent chooses between.
    Returns run_agentic's summary dict.
    """
    from red.caldera.agent_loop import run_agentic
    from red.caldera.experience import CalderaExperienceRecorder
    from red.caldera.probe import run_probe
    from red.hexstrike.integration import HexStrikeIntegration
    from red.llm import make_llm, make_llm_api

    run_root = ROOT / 'runs' / 'caldera'
    # Hard guardrail: CALDERA_LAB_HOSTS comes strictly from the environment and is never overwritten from the server.
    if not C.CALDERA_LAB_HOSTS:
        raise ValueError('CALDERA_LAB_HOSTS is empty: set allowed lab host names/IPs in the environment first')
    C.CALDERA_PAW = agent['paw']
    os.environ['CALDERA_PAW'] = agent['paw']
    from red import config as _rc
    _rc.CALDERA_PAW = agent['paw']
    client.check_paw(C.CALDERA_PAW)
    llm = make_llm()
    llm_api = make_llm_api()   # Layer 3 cascade fallback; None (off) unless RED_LLM_API_KEY/_MODEL are set
    log(f'Layer 3 (API LLM): {llm_api.model if llm_api else "off (RED_LLM_API_KEY/RED_LLM_API_MODEL not set)"}')
    run_dir = run_root / (run_label or datetime.now().strftime('%Y%m%d-%H%M%S'))

    experience_recorder = None
    probe_exp = None
    if record_experience:
        experience_recorder = CalderaExperienceRecorder(max_steps=C.CALDERA_RUN_MAX_STEPS, heads=5)
        probe_exp = CalderaExperienceRecorder(max_steps=C.CALDERA_RUN_MAX_STEPS, heads=5)
        log('Experience will be recorded to experience.npz in the run folder.')

    if _CURATED_IDS:
        log(f'  curated   : {len(_CURATED_IDS)} Windows ATT&CK abilities (filtered from Caldera YAML)')
    hexstrike = HexStrikeIntegration(hub=None, lab_hosts=C.CALDERA_LAB_HOSTS, log=log)

    ability_mem = _ability_memory(C)

    # Probe first: a short recon-only pass grounds the plan in what is actually on the target
    # (run_agentic writes its own plan from seed_facts below), instead of writing it blind from
    # the objective text alone. See red.caldera.probe. Comparison baseline for the parallel
    # architecture: same probe-then-plan treatment as run_parallel_session, for a fair timing
    # comparison between single-path and parallel.
    probe_dir = run_root / (run_dir.name + '_probe')
    probe_facts, probe_summary = run_probe(
        client, llm, objective, C.CALDERA_PAW, C.CALDERA_LAB_HOSTS, probe_dir, run_root / 'STOP',
        curated_ids=_CURATED_IDS, agent_privilege=agent.get('privilege'), rl_chooser=rl_chooser,
        experience_recorder=probe_exp, llm_api=llm_api, ability_memory=ability_mem, log=log,
    )
    if probe_exp is not None and probe_exp.transitions:
        probe_exp_path = probe_dir / 'experience.npz'
        probe_exp.save(probe_exp_path)
        _merge_into_experience_pool([probe_exp_path], log=log)

    log('\nStarting. Each step is printed below.')
    summary = run_agentic(client, llm, objective, C.CALDERA_PAW, C.CALDERA_LAB_HOSTS, run_dir,
                          stop_file=run_root / 'STOP', max_steps=C.CALDERA_RUN_MAX_STEPS,
                          ability_memory=ability_mem,
                          max_seconds=C.CALDERA_RUN_MAX_SECONDS,
                          max_failures=C.CALDERA_MAX_CONSECUTIVE_FAILURES,
                          rl_chooser=rl_chooser,
                          experience_recorder=experience_recorder,
                          llm_api=llm_api,
                          curated_ids=_CURATED_IDS,
                          hexstrike=hexstrike,
                          agent_privilege=agent.get('privilege'),
                          seed_facts=probe_facts,
                          log=log)

    if experience_recorder is not None and experience_recorder.transitions:
        exp_path = run_dir / 'experience.npz'
        experience_recorder.save(exp_path)
        log(f'Experience saved: {len(experience_recorder.transitions)} transitions → {exp_path}')
        _merge_into_experience_pool([exp_path], log=log)
        if use_rl and summary['llm_actions'] > 0:
            from red.caldera.retrain import retrain_after_run
            candidate = retrain_after_run(run_root, GENERAL_CKPT, run_dir / 'general_after_run.pt')
            log('Automatic retraining (step 10): ' + (
                f'candidate saved to {candidate}' if candidate else 'not enough transitions, nothing saved'))
    elif experience_recorder is not None:
        log('No transitions recorded (techniques not mapped to CAGE-4).')

    if summary['objective_reached']:
        log(f"\nDone. Objective achieved. Evidence from output: {summary['evidence']}")
    else:
        log(f"\nDone. Objective not achieved. Steps sent: {summary['steps_sent']}. "
            f"Stop reason: {summary['stop']}.")
    log(f'Log: {run_dir}')
    log('Operation closed on Caldera. Caldera can run cleanup for actions already executed.')
    return summary


def _load_bootstrapped_dqn_agents(use_specialists: bool = False):
    """Load Bootstrapped DQN agents (pure DQN target_mode='dqn', Osband et al. 2016).

    Defaults to the calibrated general / fine-tuned checkpoint (``GENERAL_CKPT``) across all stages
    to avoid Q-value overestimation observed in legacy ``hierarchical_stage1_ep500.pt`` and untrained
    ``hierarchical_stage2_ep500.pt`` (pass ``use_specialists=True`` only for ablation tests).
    """
    if not GENERAL_CKPT.exists():
        print(f'Checkpoint not found: {GENERAL_CKPT.relative_to(ROOT)}. Running without RL tier.')
        return None, 0.85, 0.8
    try:
        from red.agents.rl import BootstrappedDQNAgent
        from red.caldera.choosers import read_gate_lock
        general = BootstrappedDQNAgent.load(GENERAL_CKPT)
        agents = {'general': general, 'stage1': general, 'stage2': general, 'stage3': general}
        if use_specialists:
            stage_map = {'stage1': HIERARCHICAL_CKPTS['recon'],
                         'stage2': HIERARCHICAL_CKPTS['advance'],
                         'stage3': HIERARCHICAL_CKPTS['impact']}
            for stage, ckpt in stage_map.items():
                if ckpt.exists():
                    loaded = BootstrappedDQNAgent.load(ckpt)
                    if loaded.updates > 0:
                        agents[stage] = loaded
        for a in agents.values():
            a.online.eval()
        theta, delta = read_gate_lock(GATE_LOCK) if GATE_LOCK.exists() else (0.85, 0.8)
        print(f'Bootstrapped DQN loaded ({GENERAL_CKPT.name}): {", ".join(sorted(agents))}. Gate: tau>={theta}, sigma<={delta}.')
        return agents, theta, delta
    except Exception as exc:
        print(f'Bootstrapped DQN failed to load: {exc}. Running without RL tier.')
        return None, 0.85, 0.8


def run_stage_pipelined_session(client, C, agent, objective, llm_local, llm_api=None,
                                rl_agents=None, theta=0.85, delta=0.8,
                                stop_policy=None, num_paths=3, run_label='path_parallel',
                                architecture='path_parallel', cti_clues=(), log=print):
    """Non-interactive launcher via AgentHarness (Inspect-style Scenario -> Guardrails -> Solver -> Purple Scorer)."""
    from red.caldera.action_kb import sync_yaml_abilities
    from red.caldera.client import CalderaClient
    from red.caldera.experience import CalderaExperienceRecorder
    from red.caldera.harness import AgentHarness, AgentSolver, EvalScenario
    from red.llm.lesson_cache import LessonCache

    run_root = ROOT / 'runs' / 'caldera'
    stop_file = run_root / 'STOP'
    if stop_file.exists():
        stop_file.unlink()
    run_dir = run_root / (f'{run_label}_' + datetime.now().strftime('%Y%m%d-%H%M%S'))
    lab_hosts = tuple(C.CALDERA_LAB_HOSTS)
    if not lab_hosts:
        raise ValueError('CALDERA_LAB_HOSTS is empty: set allowed lab host names/IPs in the environment first')
    C.CALDERA_PAW = agent['paw']
    client.check_paw(C.CALDERA_PAW)
    lab_hosts = _effective_lab_hosts(lab_hosts, agent)

    # Auto-register bundled discovery, custom lab abilities & previously synthesized abilities onto Caldera
    synced_ids = sync_yaml_abilities(
        client,
        [
            ROOT / 'docs' / 'bundled_discovery_abilities.yml',
            ROOT / 'docs' / 'windows_abilities_redagent.yml',
            ROOT / 'docs' / 'lab_safe_impact_abilities.yml',
            run_root / 'synthesized_abilities.yml',
        ],
        log=log,
    )
    effective_curated = (_CURATED_IDS | frozenset(synced_ids)) if _CURATED_IDS is not None else None

    exp_rec = CalderaExperienceRecorder(max_steps=C.CALDERA_RUN_MAX_STEPS, heads=5, bootstrap_p=0.5)
    scenario = EvalScenario(
        scenario_id=run_dir.name,
        name=run_label,
        objective=objective,
        paw=agent['paw'],
        lab_hosts=lab_hosts,
        cti_clues=tuple(cti_clues or ()),
        num_paths=num_paths,
        num_workers=num_paths,
        max_steps_budget=C.CALDERA_RUN_MAX_STEPS,
        max_seconds=C.CALDERA_RUN_MAX_SECONDS,
        stop_policy=stop_policy or getattr(C, 'PIPELINE_STOP_POLICY', 'first_win'),
        agent_privilege=agent.get('privilege'),
        blocked_executors=tuple(C.CALDERA_BLOCKED_EXECUTORS),
        curated_ids=effective_curated,
    )
    solver = AgentSolver(
        name=f'{architecture}_{"rl_llm" if rl_agents else "full_llm"}',
        kind=architecture,
        llm_local=llm_local,
        llm_api=llm_api,
        rl_agents=rl_agents,
        theta=theta,
        delta=delta,
    )
    harness = AgentHarness()
    h_res = harness.run(
        scenario=scenario,
        solver=solver,
        make_client=CalderaClient,
        run_dir=run_dir,
        stop_file=stop_file,
        ability_memory=_ability_memory(C),
        experience_recorder=exp_rec,
        lesson_cache=LessonCache(run_root / 'lesson_cache.json'),
        max_reactive_dispatches=(C.PIPELINE_MAX_REACTIVE_DISPATCHES or 1),
        log=log,
    )
    if exp_rec.transitions:
        _merge_into_experience_pool([run_dir / 'experience.npz'], log=log)
    s = h_res['raw']['summary']
    sc = h_res['score']
    log(f"\nAgentHarness ({sc['solver']}) finished in {sc['elapsed_s']:.1f}s  stop={sc['stop']}  "
        f"chains={sc['kill_chains_completed']}  RL_offload={sc['rl_offload_pct']:.1f}%  "
        f"TTPs={len(sc['techniques_succeeded'])}  audit_ok={sc['audit_valid']}")
    log(f"  RL={s['rl_successes']}/{s['rl_attempts']}  "
        f"LocalLLM={s['local_llm_successes']}/{s['local_llm_attempts']}  "
        f"API={s['api_llm_successes']}/{s['api_llm_attempts']}  "
        f"Replay={s['replay_transitions']} transitions")
    log(f"  Purple Team export: {sc['purple_export_file']}")
    log(f'  Logs: {run_dir}')
    return h_res['raw']


def caldera_run_stage_pipelined():
    """Interactive menu launcher (option p) for the Slides 8-10 Path-Parallel Multi-Kill-Chain architecture."""
    from red import config as C
    from red.caldera.client import CalderaClient, CalderaError
    from red.caldera.scope import ScopeViolation
    from red.llm import make_llm, make_llm_api

    print('\n=== RED TEAM MULTI-WORKER AGENT ===')
    if not C.CALDERA_URL or not C.CALDERA_API_KEY or not C.CALDERA_LAB_HOSTS:
        print('Set CALDERA_URL, CALDERA_API_KEY, and CALDERA_LAB_HOSTS first. Nothing contacted.')
        return
    if not check_ollama():
        print('Cancelled: Ollama or the model is not ready. Check with option o.')
        return
    client = CalderaClient()
    try:
        agent = _auto_pick_lab_agent(client, C)
        if agent is None:
            print('Cancelled: no live trusted lab agent available on Caldera. Nothing sent.')
            return
        print(f"  Target   : {agent.get('host')} (paw={agent['paw']}, trusted={_agent_is_trusted(agent)}, "
              f"last_seen={agent.get('last_seen') or 'unknown'})")
        objective = _ask_objective()
        tier_in = input('Mode: 1 = Full LLM (Checkpoint 1), 2 = RL + Local LLM + API LLM (default): ').strip() or '2'
        policy_in = input('Stop policy: 1 = First-Win (default), 2 = Full Coverage (all kill chains): ').strip() or '1'
        stop_policy = 'full_coverage' if policy_in == '2' else 'first_win'
        if tier_in == '1':
            rl_agents, theta, delta = None, 0.85, 0.8
            print('Running in Full LLM mode (Checkpoint 1: RL tier bypassed).')
        else:
            rl_agents, theta, delta = _load_bootstrapped_dqn_agents()
        llm_local = make_llm()
        llm_api = make_llm_api()
        run_stage_pipelined_session(
            client, C, agent, objective, llm_local, llm_api=llm_api,
            rl_agents=rl_agents, theta=theta, delta=delta, stop_policy=stop_policy,
            architecture='path_parallel',
        )
    except (CalderaError, ScopeViolation, ValueError) as exc:
        print(f'Stopped: {exc}')
    except KeyboardInterrupt:
        print('\nInterrupted.')


def caldera_retrain():
    """Fine-tune the RL agent from experience_merged.npz (menu h). No prompts — runs immediately.

    Always trains from experience_merged.npz (which auto-accumulates after every run).
    Replaces general_seed42_ft1.pt in-place and deletes any older ft checkpoints.
    GENERAL_CKPT is updated in this session so menu g picks it up immediately.
    """
    global GENERAL_CKPT
    from red.caldera.retrain import retrain_from_checkpoint

    merged_path = ROOT / 'runs' / 'experience_merged.npz'
    if not merged_path.exists():
        print('No experience_merged.npz found. Run one autonomous operation (g) first.')
        return

    import numpy as np
    n_trans = np.load(merged_path)['feature'].shape[0]
    print(f'experience_merged.npz: {n_trans} transitions')

    base_ckpt = (CKPT_DIR / 'general_v2_seed42_ep500.pt'
                 if (CKPT_DIR / 'general_v2_seed42_ep500.pt').exists()
                 else CKPT_DIR / 'hierarchical_stage0_ep500.pt')
    if not base_ckpt.exists():
        print(f'Base checkpoint not found ({base_ckpt.name}). Train in simulation first.')
        return

    out_path = CKPT_DIR / 'general_seed42_ft1.pt'

    print(f'Source : {base_ckpt.name}')
    print(f'Output : {out_path.name}  (will overwrite if exists)')
    print(f'Steps  : 500')

    # Remove existing ft checkpoint so retrain_from_checkpoint can write cleanly.
    if out_path.exists():
        out_path.unlink()

    try:
        saved = retrain_from_checkpoint(base_ckpt, [merged_path], out_path, n_steps=500)
        if saved is None:
            print('Nothing saved: not enough transitions for one gradient step.')
            return
        # Delete any stale ft2, ft3, … that might exist from old runs.
        for stale in sorted(CKPT_DIR.glob('general_seed42_ft[2-9]*.pt')):
            stale.unlink()
            print(f'Deleted stale checkpoint: {stale.name}')
        GENERAL_CKPT = out_path
        print(f'\nDone. {out_path.name} saved — menu g now uses this checkpoint.')
    except Exception as exc:
        print(f'Fine-tuning failed: {type(exc).__name__}: {exc}')


def run_cage4_multiworker_menu():
    """Run the Slides 8-10 Path-Parallel Multi-Worker architecture directly on CybORG CAGE-4."""
    from red.simulator.cage4_sim import main as cage4_sim_main
    seed_in = input('Validation seed (30000-39999, Enter = 30000): ').strip() or '30000'
    from red import config as C
    use_llm = input(f'Use local Ollama {C.LLM_MODEL}? (y/n, Enter = y): ').strip().lower() != 'n'
    compare = input('Compare side-by-side with CAGE-4 baseline? (y/n, Enter = y): ').strip().lower() != 'n'
    if use_llm and not check_ollama():
        print('Ollama not ready. Cancel or re-run with n for RL-only.')
        return
    argv = ['--seed', seed_in, '--llm', 'ollama' if use_llm else 'none']
    if compare:
        argv.append('--compare')
    cage4_sim_main(argv)


def launch_studio_ui():
    """Start the minimalist RED_AGENT Thesis Studio Web UI (Orchestration + Detail Trace)."""
    from red.web.studio import main as studio_main
    port_in = input('Studio port (Enter = 8500): ').strip() or '8500'
    try:
        port = int(port_in)
    except ValueError:
        print('Invalid port number.')
        return
    studio_main(['--host', '0.0.0.0', '--port', str(port), '--runs-dir', str(ROOT / 'runs')])


def main():
    while True:
        print(MENU)
        try:
            choice = input('Choice: ').strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if choice == 'q':
            return
        if choice in NOT_READY:
            print(NOT_READY[choice])
        elif choice in ACTIONS:
            ACTIONS[choice]()
        else:
            print('Unknown choice.')
            continue
        try:
            input('\nPress Enter to return to the menu...')
        except (EOFError, KeyboardInterrupt):
            print()
            return


if __name__ == '__main__':
    main()

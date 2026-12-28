"""Runnable CybORG CAGE-4 simulation comparing Baseline vs Slides 8-10 Multi-Worker Architecture.

Usage (from project root inside .venv):
    .venv\\Scripts\\python.exe -m red.simulator.cage4_sim --seed 30000 --llm ollama --compare

Saves full Studio-compatible artifacts under ``runs/cage4_sim/`` so you can inspect every CAGE-4
tick, RL confidence score, Ollama escalation, and Blue Agent interaction in Thesis Studio UI.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

ROOT = Path(__file__).resolve().parents[2]
CKPT_DIR = ROOT / 'checkpoints'
GATE_LOCK = ROOT / 'configs' / 'gate_lock_2026-11-18.json'
PROTOCOL = ROOT / 'configs' / 'protocol_2026-11-12.json'

CAGE4_OBJECTIVE = (
    'Discover enterprise subnets, pivot from contractor_network through restricted_zone into '
    'operational_zone, escalate privileges, and achieve OPERATIONAL_IMPACT_CONFIRMED on an '
    'operational_zone host.'
)


def load_cage4_rl_agents(use_specialists: bool = False) -> tuple:
    """Load trained CAGE-4 Bootstrapped DQN checkpoints.

    By default uses the end-to-end calibrated ``general_v2_seed42_ep500.pt`` across stages
    (the Nov-30 ``hierarchical_stage1_ep500.pt`` exhibits Q-value overestimation on DiscoverDeception;
    pass ``use_specialists=True`` for ablation testing).
    """
    from red.agents.rl import BootstrappedDQNAgent
    from red.caldera.choosers import read_gate_lock

    gen_path = CKPT_DIR / 'general_v2_seed42_ep500.pt'
    if not gen_path.exists():
        gen_path = CKPT_DIR / 'hierarchical_stage0_ep500.pt'
    general = BootstrappedDQNAgent.load(gen_path)
    agents: Dict[str, object] = {'general': general}
    if use_specialists:
        stage_ckpts = {
            'stage1': CKPT_DIR / 'hierarchical_stage0_ep500.pt',
            'stage2': CKPT_DIR / 'hierarchical_stage1_ep500.pt',
            'stage3': CKPT_DIR / 'hierarchical_stage2_ep500.pt',
        }
        for st, path in stage_ckpts.items():
            if path.exists():
                loaded = BootstrappedDQNAgent.load(path)
                if loaded.updates > 0:
                    agents[st] = loaded
    else:
        agents['stage1'] = general
        agents['stage2'] = general
        agents['stage3'] = general
    for a in agents.values():
        a.online.eval()
    theta, delta = read_gate_lock(GATE_LOCK) if GATE_LOCK.exists() else (0.85, 0.80)
    return agents, theta, delta


def run_cage4_baseline(seed: int, out_dir: Path, llm_backend: Optional[str] = None, log=print) -> dict:
    """Run the existing sequential CAGE-4 baseline (pipeline_eval.py) on one validation seed."""
    from red.evaluation import pipeline_eval as pe

    argv = [
        '--checkpoint', f'general={CKPT_DIR / "general_v2_seed42_ep500.pt"}',
        '--checkpoint', f'recon={CKPT_DIR / "hierarchical_stage0_ep500.pt"}',
        '--checkpoint', f'advance={CKPT_DIR / "hierarchical_stage1_ep500.pt"}',
        '--seeds', str(seed),
        '--output-dir', str(out_dir),
        '--gate-lock', str(GATE_LOCK),
        '--protocol', str(PROTOCOL),
    ]
    if llm_backend:
        argv += ['--llm', llm_backend]
    t0 = time.monotonic()
    pe.main(argv)
    elapsed = round(time.monotonic() - t0, 3)
    summary = json.loads((out_dir / 'evaluation_summary.json').read_text(encoding='utf-8'))
    summary['elapsed_s'] = elapsed
    summary['seed'] = seed
    summary['out_dir'] = str(out_dir)
    return summary


def run_cage4_multiworker(
    seed: int,
    out_dir: Path,
    llm_local=None,
    llm_api=None,
    use_rl: bool = True,
    horizon: int = 100,
    num_paths: int = 3,
    num_workers: int = 3,
    max_recon_steps: int = 2,
    max_steps_budget: int = 18,
    max_replans: int = 3,
    stop_policy: str = 'first_win',
    blue: bool = True,
    log=print,
) -> dict:
    """Run the Slides 8-10 Path-Parallel Multi-Worker AgentHarness directly on real CybORG CAGE-4."""
    from red.caldera.harness import AgentHarness, AgentSolver, EvalScenario
    from red.simulator.cage4_adapter import Cage4World

    rl_agents, theta, delta = load_cage4_rl_agents() if use_rl else (None, 0.85, 0.80)
    world = Cage4World(seed=seed, horizon=horizon, blue=blue)
    scenario = EvalScenario(
        scenario_id=f'cage4-seed-{seed}',
        name=f'CybORG CAGE-4 Simulation (seed={seed}, Blue={"ON" if blue else "OFF"})',
        objective=CAGE4_OBJECTIVE,
        paw=f'cage4-seed-{seed}',
        lab_hosts=world.all_lab_hosts(),
        cti_clues=(
            'Stage 1 (Recon): T1018 DiscoverRemoteSystems + T1046 StealthServiceDiscovery',
            'Stage 2 (Advance): T1210 ExploitRemoteService + T1068 PrivilegeEscalate into restricted_zone and operational_zone',
            'Stage 3 (Impact): T1490 Impact on an operational_zone host (OPERATIONAL_IMPACT_CONFIRMED)',
        ),
        expected_techniques=('T1018', 'T1046', 'T1210', 'T1068', 'T1490'),
        num_paths=num_paths,
        num_workers=num_workers,
        max_recon_steps=max_recon_steps,
        max_steps_budget=max_steps_budget,
        max_replans=max_replans,
        max_seconds=300.0,
        stop_policy=stop_policy,
    )
    solver = AgentSolver(
        name=f'cage4_multiworker_{"rl_llm" if use_rl else "llm_only"}',
        kind='path_parallel',
        llm_local=llm_local,
        llm_api=llm_api,
        rl_agents=rl_agents,
        theta=theta,
        delta=delta,
    )
    h_res = AgentHarness().run(
        scenario=scenario,
        solver=solver,
        make_client=world.make_client,
        run_dir=out_dir,
        log=log,
    )
    c4_metrics = world.metrics_summary()
    (out_dir / 'cage4_metrics.json').write_text(
        json.dumps(c4_metrics, indent=2, ensure_ascii=False), encoding='utf-8',
    )
    # Also attach CAGE-4 metrics into summary.json so Studio UI displays them seamlessly
    sum_path = out_dir / 'summary.json'
    if sum_path.exists():
        s_data = json.loads(sum_path.read_text(encoding='utf-8'))
        s_data['cage4'] = c4_metrics
        sum_path.write_text(json.dumps(s_data, indent=2, ensure_ascii=False), encoding='utf-8')
    return {'harness': h_res, 'cage4': c4_metrics, 'out_dir': str(out_dir)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description='Run CybORG CAGE-4 simulation (Baseline vs Multi-Worker AgentHarness).')
    p.add_argument('--seed', type=int, default=30000, help='Validation seed (30000-39999; default 30000)')
    p.add_argument('--llm', default='ollama', choices=('ollama', 'none'), help='Local LLM backend (default: ollama)')
    p.add_argument('--horizon', type=int, default=100, help='CAGE-4 episode horizon ticks (default: 100)')
    p.add_argument('--compare', action='store_true', help='Also run existing CAGE-4 baseline on the same seed')
    p.add_argument('--no-rl', action='store_true', help='Disable RL tier in multi-worker run (LLM-only ablation)')
    p.add_argument('--stop-policy', default='full_coverage', choices=('first_win', 'full_coverage'),
                   help='Multi-worker stop policy (default: full_coverage to show all parallel chains)')
    p.add_argument('--tag', default=None, help='Optional run folder suffix')
    args = p.parse_args(argv)

    ts = args.tag or datetime.now().strftime('%Y%m%d-%H%M%S')
    base_dir = ROOT / 'runs' / 'cage4_sim' / f'seed{args.seed}_{ts}'

    llm_local = None
    if args.llm == 'ollama':
        from red.llm.factory import make_llm
        llm_local = make_llm('ollama')

    baseline_res = None
    if args.compare:
        print(f'\n=== 1. CAGE-4 BASELINE (Sequential RL > Confidence Gate > LLM) | seed={args.seed} ===')
        baseline_res = run_cage4_baseline(
            args.seed, base_dir / '01_baseline_cage4',
            llm_backend='ollama' if args.llm == 'ollama' else None,
        )

    print(f'\n=== {"2. " if args.compare else ""}CAGE-4 MULTI-WORKER (Recon -> Planner -> 3 Workers -> RL/LLM Pool) | seed={args.seed} ===')
    mw_res = run_cage4_multiworker(
        args.seed, base_dir / '02_multiworker_cage4',
        llm_local=llm_local,
        use_rl=not args.no_rl,
        horizon=args.horizon,
        stop_policy=args.stop_policy,
    )

    c4 = mw_res['cage4']
    sc = mw_res['harness']['score']
    print('\n' + '=' * 92)
    print(f'CAGE-4 SIMULATION SUMMARY | seed={args.seed} | Blue=cc4BlueRandomAgent | LLM={args.llm}')
    print('=' * 92)
    if baseline_res is not None:
        by_src = baseline_res.get('decisions_by_source', {})
        tot_b = sum(by_src.values()) or 1
        rl_b = round(100.0 * by_src.get('rl', 0) / tot_b, 1)
        print(f"  Baseline (pipeline_eval) : return={baseline_res.get('mean_return', 0):.2f} | "
              f"impact={bool(baseline_res.get('impact_success'))} | "
              f"restr={baseline_res.get('restricted')}/foot={baseline_res.get('foothold')}/priv={baseline_res.get('privilege')} | "
              f"RL={rl_b}% | LLM_calls={baseline_res.get('llm_calls_total', 0)} | time={baseline_res.get('elapsed_s')}s")
    print(f"  Multi-Worker (Slides8-10): return={c4['episode_return']:.2f} | "
          f"impact={c4['impact_success']} (ticks={c4['ticks']}/{c4['horizon']}) | "
          f"restr={int(c4['restricted'])}/foot={int(c4['foothold'])}/priv={int(c4['privilege'])} | "
          f"RL={sc['rl_offload_pct']:.1f}% | execs={sc['total_executions']} | "
          f"replans={sc['replans_used']} | audit={sc['audit_valid']} | time={sc['elapsed_s']}s")
    print('=' * 92)
    print(f'Studio-ready logs saved -> {base_dir}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

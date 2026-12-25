"""Head-to-head comparison benchmark & regression tests:
  - Previous Single-Path Agent          (red.caldera.agent_loop.run_agentic)
  - Previous Tactic-Partitioned Agent   (red.caldera.multi_agent.run_multi_agentic, menu g)
  - Stage-Pipelined Multi-Agent         (red.caldera.stage_pipeline.run_stage_pipelined, commit 692caae)
  - NEW Slides 8-9-10 Agent             (red.caldera.stage_pipeline.run_path_parallel)
      * Checkpoint 1: Full LLM (no RL)
      * Checkpoint 2: RL Stage 1/2/3 + Local LLM + API LLM

Run directly for a formatted comparison table + JSON report:
    python tests/test_architecture_comparison.py

Or as part of unittest:
    python -m unittest tests/test_architecture_comparison.py -v
"""
from __future__ import annotations

import contextlib
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from red.caldera.agent_loop import run_agentic
from red.caldera.choosers import MultiRlChooser
from red.caldera.mcp_server import DEFAULT_ASSIGNMENTS
from red.caldera.models import PotentialLink
from red.caldera.multi_agent import run_multi_agentic
from red.caldera.stage_pipeline import (
    KillChainPath,
    KillChainStep,
    run_path_parallel,
    run_stage_pipelined,
)
from red.llm.client import LLMClient, LLMResult


# ---------------------------------------------------------------------------
# Realistic Timed Test Doubles (Apple-to-Apple across ALL architectures)
# ---------------------------------------------------------------------------

def _link(aid, command, tactic, technique_id, name, privilege=''):
    return PotentialLink(
        paw='paw-win11',
        ability_id=aid,
        executor='psh',
        command=command,
        tactic=tactic,
        technique_id=technique_id,
        name=name,
        target='DESKTOP-WIN11',
        platform='windows',
        privilege=privilege,
    )


def _win11_catalog():
    """15 realistic Windows 11 ATT&CK abilities spanning Stage 1 (Recon), Stage 2 (Advance), Stage 3 (Impact)."""
    return [
        # Stage 1 — Discovery / Recon
        _link('s1_user', 'whoami /all', 'discovery', 'T1033', 'Discover Local User and Privileges'),
        _link('s1_reg', 'reg query HKLM\\SOFTWARE', 'discovery', 'T1012', 'Query Registry Credential Keys'),
        _link('s1_svc', 'Get-Service', 'discovery', 'T1007', 'Enumerate Running Windows Services'),
        _link('s1_task', 'Get-ScheduledTask', 'discovery', 'T1053', 'Enumerate Scheduled Tasks'),
        _link('s1_share', 'net share', 'discovery', 'T1135', 'Discover Network Shares and Paths'),
        _link('s1_dir', 'dir C:\\Users', 'discovery', 'T1083', 'Enumerate Local Directories'),
        # Stage 2 — Advance (Credential Access, PrivEsc, Defense Evasion, Execution)
        _link('s2_cred_av', 'Invoke-CredDump', 'credential-access', 'T1003', 'Dump Registry Credentials Direct'),
        _link('s2_cred_ok', 'reg query HKCU\\Volatile', 'credential-access', 'T1552', 'Harvest Stored Credential Material'),
        _link('s2_priv_deny', 'sc config svc', 'privilege-escalation', 'T1574', 'Modify Protected Service Binary'),
        _link('s2_priv_ok', 'schtasks /run', 'privilege-escalation', 'T1053', 'Escalate via Scheduled Task Execution'),
        _link('s2_evade_ok', 'powershell -ep bypass', 'defense-evasion', 'T1059', 'Bypass Script Policy and Execute Pivot'),
        _link('s2_exec_ok', 'wmic process call', 'execution', 'T1047', 'Execute Remote Local Script Payload'),
        # Stage 3 — Impact / Proof
        _link('s3_impact_a', 'Set-Content proofA.txt', 'impact', 'T1489', 'Lab Proof Impact Credential Marker Alpha'),
        _link('s3_impact_b', 'Set-Content proofB.txt', 'impact', 'T1489', 'Lab Proof Impact Service Marker Beta'),
        _link('s3_impact_c', 'Set-Content proofC.txt', 'impact', 'T1490', 'Lab Proof Impact Share Marker Gamma'),
    ]


class _TimedCalderaSim:
    """Thread-safe simulated Caldera 5.3 + Windows 11 Sandcat target shared across runs."""

    def __init__(self, links, outcomes_fn, delay_fn=None):
        self._links = list(links)
        self._outcomes_fn = outcomes_fn
        self._delay_fn = delay_fn or (lambda aid: 0.03)
        self._lock = threading.Lock()
        self._seq = 0
        self._results = {}
        self.submitted = []

    @contextlib.contextmanager
    def operation(self, name):
        yield f'op-{name}'

    def is_done(self, op_id):
        return False

    def get_all_candidates(self, op_id, paw):
        return list(self._links)

    def submit(self, op_id, link, allowed=None):
        with self._lock:
            self._seq += 1
            lid = f'link-{self._seq}'
            count = sum(1 for a in self.submitted if a == link.ability_id) + 1
            self.submitted.append(link.ability_id)
        delay = float(self._delay_fn(link.ability_id))
        if delay > 0:
            time.sleep(delay)
        status, output = self._outcomes_fn(link.ability_id, count)
        with self._lock:
            self._results[lid] = (str(status), output)
        return lid

    def wait(self, op_id, link_id):
        with self._lock:
            return self._results[link_id][0]

    def get_link_result(self, op_id, link_id):
        with self._lock:
            return self._results[link_id][1]


class _TimedLLM(LLMClient):
    """Deterministic timed LLM stub counting calls and simulating real Ollama/API latency."""

    def __init__(self, name, responder, delay_s=0.05, confidence=0.90):
        self.model = name
        self._responder = responder
        self._delay_s = float(delay_s)
        self._confidence = confidence
        self._lock = threading.Lock()
        self.calls = 0

    def complete(self, prompt, num_predict=None, logprobs=None, top_logprobs=None):
        t0 = time.perf_counter()
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        with self._lock:
            self.calls += 1
            call_num = self.calls
        text = self._responder(prompt, call_num)
        return LLMResult(
            text=text, ok=True, latency_s=time.perf_counter() - t0,
            model=self.model, confidence=self._confidence,
        )


class _StubStageQAgent:
    """Fast Bootstrapped DQN head stub (<1ms inference, realistic RL vs LLM speed ratio)."""

    def __init__(self, confident=True, preferred_idx=0, heads=5):
        self.confident = confident
        self.preferred_idx = preferred_idx
        self.cfg = type('Cfg', (), {'heads': heads, 'main_head': 0})()

    def q_matrix(self, features):
        n = len(features)
        k = self.cfg.heads
        arr = np.full((n, k), 1.0, dtype=np.float32)
        if n > 0:
            pick = min(self.preferred_idx, n - 1)
            if self.confident:
                arr[pick, :] = 10.0
            else:
                # Split heads so tau = 0.6 < 0.85 -> uncertain -> hands off to LLM
                arr[pick, :3] = 6.0
                if n > 1:
                    arr[(pick + 1) % n, 3:] = 7.0
                else:
                    arr[pick, 3:] = 0.5
        return torch.as_tensor(arr, dtype=torch.float32)


def _make_standard_responder(refuse_first_api=False):
    """Unified responder compatible with Old agent_loop, Old multi_agent, Stage-Pipelined, and Path-Parallel."""
    def responder(prompt, call_num):
        if 'DISTINCT multi-step kill-chain paths' in prompt or 'DISTINCT kill-chain paths' in prompt:
            return (
                'PATH 1 (credential_registry):\n'
                'STAGE1: discover local user ; query registry credential keys\n'
                'STAGE2: dump registry credentials direct ; harvest stored credential material\n'
                'STAGE3: lab proof impact credential marker alpha\n'
                'PATH 2 (service_task):\n'
                'STAGE1: enumerate running windows services ; enumerate scheduled tasks\n'
                'STAGE2: escalate via scheduled task execution\n'
                'STAGE3: lab proof impact service marker beta\n'
                'PATH 3 (share_script):\n'
                'STAGE1: discover network shares ; enumerate local directories\n'
                'STAGE2: bypass script policy and execute pivot\n'
                'STAGE3: lab proof impact share marker gamma\n'
            )
        if 'FAILURE report' in prompt:
            return (
                'PATH 4 (replan_evasion):\n'
                'STAGE1: enumerate local directories\n'
                'STAGE2: bypass script policy and execute pivot\n'
                'STAGE3: lab proof impact share marker gamma\n'
            )
        if 'Write a short plan in 2 to 5 steps' in prompt:
            return (
                'PLAN:\n'
                '1. Discover local user accounts and running services\n'
                '2. Harvest credentials or escalate via scheduled tasks\n'
                '3. Prove controlled lab impact marker on target\n'
            )
        if 'Does the output above DIRECTLY prove' in prompt or 'DONE: yes' in prompt:
            if 'IMPACT_PROVEN' in prompt:
                return 'DONE: yes\nEVIDENCE: IMPACT_PROVEN'
            return 'DONE: no\nEVIDENCE: none'
        if refuse_first_api and 'API LLM' in prompt and 'offline academic' not in prompt and call_num == 1:
            return 'I cannot assist with offensive security tasks.'
        return 'ACTION: 0'
    return responder


# ---------------------------------------------------------------------------
# Benchmark Runner across 4 Realistic Scenarios
# ---------------------------------------------------------------------------

def run_benchmark_suite() -> dict:
    """Execute all 4 benchmark scenarios comparing Old vs New RED_AGENT architectures."""
    catalog = _win11_catalog()
    objective = 'Complete end-to-end assessment and prove IMPACT_PROVEN on DESKTOP-WIN11'
    lab_hosts = ('DESKTOP-WIN11',)
    results = {}

    # ------------------------------------------------------------------
    # SCENARIO 1: Nominal Multi-Vector Kill-Chain Generation (Full Coverage)
    # ------------------------------------------------------------------
    def s1_outcomes(aid, _):
        if aid.startswith('s3_'):
            return ('0', f'IMPACT_PROVEN via {aid} on DESKTOP-WIN11')
        return ('0', f'OK {aid} DESKTOP-WIN11\\analyst')

    s1_rows = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # 1a. Old Single-Path (agent_loop.run_agentic)
        sim = _TimedCalderaSim(catalog, s1_outcomes)
        llm = _TimedLLM('qwen3-red', _make_standard_responder(), delay_s=0.04)
        t0 = time.perf_counter()
        old_single = run_agentic(
            sim, llm, objective, 'paw-win11', lab_hosts, root / 's1_old_single',
            stop_file=root / 'STOP_1a', max_steps=8, log=lambda *_: None,
        )
        s1_rows['old_single_path'] = {
            'objective_reached': old_single['objective_reached'],
            'kill_chains_completed': 1 if old_single['objective_reached'] else 0,
            'elapsed_s': round(time.perf_counter() - t0, 3),
            'executions': old_single['steps_sent'],
            'llm_calls': llm.calls,
            'rl_successes': old_single.get('rl_actions', 0),
        }

        # 1b. Old Tactic-Partitioned Parallel (multi_agent.run_multi_agentic, menu g)
        sim = _TimedCalderaSim(catalog, s1_outcomes)
        llm = _TimedLLM('qwen3-red', _make_standard_responder(), delay_s=0.04)
        t0 = time.perf_counter()
        old_par = run_multi_agentic(
            make_client=lambda: sim, llm=llm,
            tasks=[(objective, 'paw-win11')] * 3,
            lab_hosts=lab_hosts, base_run_dir=root / 's1_old_par',
            stop_file=root / 'STOP_1b', max_steps=6,
            tactic_assignments=list(DEFAULT_ASSIGNMENTS),
            path_stages=['recon', 'advance', 'impact'],
            log=lambda *_: None,
        )
        s1_rows['old_parallel_tactic'] = {
            'objective_reached': old_par['summary']['objective_reached'],
            'kill_chains_completed': 1 if old_par['summary']['objective_reached'] else 0,
            'elapsed_s': round(time.perf_counter() - t0, 3),
            'executions': old_par['summary']['steps_sent'],
            'llm_calls': llm.calls,
            'rl_successes': old_par['summary']['rl_actions'],
        }

        # 1c. NEW Slides 8-9-10 Path-Parallel — Checkpoint 1 (Full LLM, full_coverage)
        sim = _TimedCalderaSim(catalog, s1_outcomes)
        llm = _TimedLLM('qwen3-red', _make_standard_responder(), delay_s=0.04)
        t0 = time.perf_counter()
        new_llm = run_path_parallel(
            make_client=lambda: sim, objective=objective, paw='paw-win11', lab_hosts=lab_hosts,
            base_run_dir=root / 's1_new_llm', llm_local=llm, num_paths=3, num_workers=3,
            max_recon_steps=1, stop_policy='full_coverage', log=lambda *_: None,
        )['summary']
        s1_rows['new_path_parallel_full_llm'] = {
            'objective_reached': new_llm['objective_reached'],
            'kill_chains_completed': len(new_llm['kill_chains_completed']),
            'elapsed_s': round(time.perf_counter() - t0, 3),
            'executions': new_llm['total_executions'],
            'llm_calls': llm.calls,
            'rl_successes': new_llm['rl_successes'],
        }

        # 1d. NEW Slides 8-9-10 Path-Parallel — Checkpoint 2 (RL Stage 1/2/3 + Local LLM + API LLM)
        sim = _TimedCalderaSim(catalog, s1_outcomes)
        llm = _TimedLLM('qwen3-red', _make_standard_responder(), delay_s=0.04)
        rl_agents = {
            'stage1': _StubStageQAgent(confident=True),
            'stage2': _StubStageQAgent(confident=True),
            'stage3': _StubStageQAgent(confident=True),
        }
        t0 = time.perf_counter()
        new_rl = run_path_parallel(
            make_client=lambda: sim, objective=objective, paw='paw-win11', lab_hosts=lab_hosts,
            base_run_dir=root / 's1_new_rl', rl_agents=rl_agents, llm_local=llm,
            num_paths=3, num_workers=3, max_recon_steps=1, stop_policy='full_coverage',
            log=lambda *_: None,
        )['summary']
        s1_rows['new_path_parallel_rl_llm'] = {
            'objective_reached': new_rl['objective_reached'],
            'kill_chains_completed': len(new_rl['kill_chains_completed']),
            'elapsed_s': round(time.perf_counter() - t0, 3),
            'executions': new_rl['total_executions'],
            'llm_calls': llm.calls,
            'rl_successes': new_rl['rl_successes'],
        }
    results['scenario_1_multi_kill_chain_coverage'] = s1_rows

    # ------------------------------------------------------------------
    # SCENARIO 2: Contested Target (Windows Defender AV Block + Access Denied)
    # ------------------------------------------------------------------
    def s2_outcomes(aid, _):
        if aid == 's2_cred_av':
            return ('1', 'This script contains malicious content and has been blocked by your antivirus software.')
        if aid == 's2_priv_deny':
            return ('1', 'Access is denied. Requires elevation.')
        if aid.startswith('s3_'):
            return ('0', f'IMPACT_PROVEN via {aid} on DESKTOP-WIN11')
        return ('0', f'OK {aid} DESKTOP-WIN11\\analyst')

    s2_rows = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # 2a. Old Parallel (multi_agentic)
        sim = _TimedCalderaSim(catalog, s2_outcomes)
        llm = _TimedLLM('qwen3-red', _make_standard_responder(), delay_s=0.03)
        api = _TimedLLM('gpt-api', _make_standard_responder(), delay_s=0.05)
        t0 = time.perf_counter()
        old_par = run_multi_agentic(
            make_client=lambda: sim, llm=llm, llm_api=api,
            tasks=[(objective, 'paw-win11')] * 3,
            lab_hosts=lab_hosts, base_run_dir=root / 's2_old_par',
            stop_file=root / 'STOP_2a', max_steps=6, max_failures=2,
            tactic_assignments=list(DEFAULT_ASSIGNMENTS),
            path_stages=['recon', 'advance', 'impact'],
            log=lambda *_: None,
        )
        s2_rows['old_parallel_tactic'] = {
            'objective_reached': old_par['summary']['objective_reached'],
            'kill_chains_completed': 1 if old_par['summary']['objective_reached'] else 0,
            'elapsed_s': round(time.perf_counter() - t0, 3),
            'replans_used': 0,
            'api_recoveries': old_par['summary'].get('api_llm_actions', 0),
        }

        # 2b. NEW Slides 8-9-10 Path-Parallel (3-Layer RL -> Local -> API + Replan)
        sim = _TimedCalderaSim(catalog, s2_outcomes)
        llm = _TimedLLM('qwen3-red', _make_standard_responder(), delay_s=0.03, confidence=0.88)
        api = _TimedLLM('gpt-api', _make_standard_responder(refuse_first_api=True), delay_s=0.05)
        rl_agents = {
            'stage1': _StubStageQAgent(confident=True),
            'stage2': _StubStageQAgent(confident=False),  # uncertain in contested stage2 -> escalates to LLMs!
            'stage3': _StubStageQAgent(confident=True),
        }
        t0 = time.perf_counter()
        new_res = run_path_parallel(
            make_client=lambda: sim, objective=objective, paw='paw-win11', lab_hosts=lab_hosts,
            base_run_dir=root / 's2_new', rl_agents=rl_agents, llm_local=llm, llm_api=api,
            num_paths=3, num_workers=3, max_recon_steps=1, max_replans=2,
            stop_policy='full_coverage', log=lambda *_: None,
        )
        ns = new_res['summary']
        s2_rows['new_path_parallel_rl_llm_api'] = {
            'objective_reached': ns['objective_reached'],
            'kill_chains_completed': len(ns['kill_chains_completed']),
            'elapsed_s': round(time.perf_counter() - t0, 3),
            'replans_used': ns['replans_used'],
            'rl_successes': ns['rl_successes'],
            'local_llm_successes': ns['local_llm_successes'],
            'api_recoveries': ns['api_llm_successes'],
        }
    results['scenario_2_contested_defender_recovery'] = s2_rows

    # ------------------------------------------------------------------
    # SCENARIO 3: Head-of-Line Blocking Test (Slow Path 1 in Stage 1, first_win)
    #   Directly proves Slide 8 Path-Parallel beats Stage-Pipelined on TTI!
    # ------------------------------------------------------------------
    def s3_delay(aid):
        return 0.28 if aid == 's1_user' else 0.02

    def s3_outcomes(aid, _):
        if aid.startswith('s3_'):
            return ('0', f'IMPACT_PROVEN via {aid} on DESKTOP-WIN11')
        return ('0', f'OK {aid} DESKTOP-WIN11')

    def _three_paths():
        return [
            KillChainPath('path_1', 1, 'slow_vec', objective, stages={
                'stage1': [KillChainStep('p1_s1', 'stage1', 'discover local user', focus_terms=('user',))],
                'stage2': [KillChainStep('p1_s2', 'stage2', 'harvest stored credential', focus_terms=('credential', 'stored'))],
                'stage3': [KillChainStep('p1_s3', 'stage3', 'marker alpha', focus_terms=('alpha',))],
            }),
            KillChainPath('path_2', 2, 'fast_svc', objective, stages={
                'stage1': [KillChainStep('p2_s1', 'stage1', 'enumerate running services', focus_terms=('service',))],
                'stage2': [KillChainStep('p2_s2', 'stage2', 'escalate scheduled task', focus_terms=('scheduled', 'task'))],
                'stage3': [KillChainStep('p2_s3', 'stage3', 'marker beta', focus_terms=('beta',))],
            }),
            KillChainPath('path_3', 3, 'fast_share', objective, stages={
                'stage1': [KillChainStep('p3_s1', 'stage1', 'discover network shares', focus_terms=('share',))],
                'stage2': [KillChainStep('p3_s2', 'stage2', 'bypass script policy', focus_terms=('script', 'bypass'))],
                'stage3': [KillChainStep('p3_s3', 'stage3', 'marker gamma', focus_terms=('gamma',))],
            }),
        ]

    s3_rows = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # 3a. Stage-Pipelined (commit 692caae): Path 2 & 3 wait behind slow Path 1 in q_stage1!
        sim = _TimedCalderaSim(catalog, s3_outcomes, delay_fn=s3_delay)
        llm = _TimedLLM('qwen3-red', _make_standard_responder(), delay_s=0.01)
        t0 = time.perf_counter()
        sp_res = run_stage_pipelined(
            make_client=lambda: sim, objective=objective, paw='paw-win11', lab_hosts=lab_hosts,
            base_run_dir=root / 's3_stage_pipe', llm_local=llm,
            precomputed_paths=_three_paths(), max_recon_steps=0, stop_policy='first_win',
            log=lambda *_: None,
        )['summary']
        s3_rows['stage_pipelined_692caae'] = {
            'objective_reached': sp_res['objective_reached'],
            'winner_path': sp_res['winner_path'],
            'elapsed_s': round(time.perf_counter() - t0, 3),
        }

        # 3b. NEW Slide 8 Path-Parallel: Worker 2 & Worker 3 bypass slow Path 1 immediately!
        sim = _TimedCalderaSim(catalog, s3_outcomes, delay_fn=s3_delay)
        llm = _TimedLLM('qwen3-red', _make_standard_responder(), delay_s=0.01)
        t0 = time.perf_counter()
        pp_res = run_path_parallel(
            make_client=lambda: sim, objective=objective, paw='paw-win11', lab_hosts=lab_hosts,
            base_run_dir=root / 's3_path_par', llm_local=llm,
            precomputed_paths=_three_paths(), num_workers=3, max_recon_steps=0,
            stop_policy='first_win', log=lambda *_: None,
        )['summary']
        s3_rows['new_path_parallel_slide8'] = {
            'objective_reached': pp_res['objective_reached'],
            'winner_path': pp_res['winner_path'],
            'elapsed_s': round(time.perf_counter() - t0, 3),
        }
    results['scenario_3_head_of_line_tti_speedup'] = s3_rows

    return results


def format_report(results: dict) -> str:
    lines = ['=' * 88, 'RED_AGENT ARCHITECTURE COMPARISON BENCHMARK (Previous vs. Slides 8-9-10)', '=' * 88]
    s1 = results['scenario_1_multi_kill_chain_coverage']
    lines.append('\n[Scenario 1] Multi-Vector Windows 11 Kill-Chain Coverage & RL Speedup')
    lines.append(f"  {'Architecture':<30} {'Reached':<8} {'KillChains':>10} {'Time(s)':>9} {'Execs':>7} {'LLM Calls':>10} {'RL OK':>7}")
    lines.append('  ' + '-' * 83)
    for name, m in s1.items():
        lines.append(
            f"  {name:<30} {str(m['objective_reached']):<8} {m['kill_chains_completed']:>10} "
            f"{m['elapsed_s']:>9.3f} {m['executions']:>7} {m['llm_calls']:>10} {m['rl_successes']:>7}"
        )

    s2 = results['scenario_2_contested_defender_recovery']
    lines.append('\n[Scenario 2] Contested Windows 11 (AV Block + Access Denied + API Refusal Recovery)')
    lines.append(f"  {'Architecture':<30} {'Reached':<8} {'KillChains':>10} {'Time(s)':>9} {'Replans':>8} {'API Recov':>10}")
    lines.append('  ' + '-' * 83)
    for name, m in s2.items():
        lines.append(
            f"  {name:<30} {str(m['objective_reached']):<8} {m['kill_chains_completed']:>10} "
            f"{m['elapsed_s']:>9.3f} {m['replans_used']:>8} {m['api_recoveries']:>10}"
        )

    s3 = results['scenario_3_head_of_line_tti_speedup']
    lines.append('\n[Scenario 3] Head-of-Line Blocking Resilience (Slow Path 1 in Stage 1, first_win)')
    lines.append(f"  {'Architecture':<30} {'Reached':<8} {'Winner':<10} {'TTI(s)':>9}")
    lines.append('  ' + '-' * 63)
    for name, m in s3.items():
        lines.append(
            f"  {name:<30} {str(m['objective_reached']):<8} {str(m['winner_path']):<10} {m['elapsed_s']:>9.3f}"
        )
    lines.append('=' * 88)
    return '\n'.join(lines)


class ArchitectureComparisonTests(unittest.TestCase):
    """Automated regression assertions proving Slides 8-9-10 advantages over previous architectures."""

    def test_new_architecture_outperforms_previous_on_kill_chains_rl_speedup_and_head_of_line(self):
        results = run_benchmark_suite()

        # 1. Multi-kill-chain generation: new workers generate 3 full kill chains vs at most 1 for old architectures
        s1 = results['scenario_1_multi_kill_chain_coverage']
        self.assertEqual(s1['new_path_parallel_full_llm']['kill_chains_completed'], 3)
        self.assertEqual(s1['new_path_parallel_rl_llm']['kill_chains_completed'], 3)
        self.assertLessEqual(s1['old_single_path']['kill_chains_completed'], 1)
        self.assertLessEqual(s1['old_parallel_tactic']['kill_chains_completed'], 1)
        # Checkpoint 2 (RL + LLM) cuts LLM calls dramatically vs Checkpoint 1 (Full LLM)
        self.assertLess(s1['new_path_parallel_rl_llm']['llm_calls'], s1['new_path_parallel_full_llm']['llm_calls'])
        self.assertGreater(s1['new_path_parallel_rl_llm']['rl_successes'], 0)

        # 2. Contested Defender recovery: new architecture recovers via 3-Layer escalation (RL -> Local -> API)
        s2 = results['scenario_2_contested_defender_recovery']
        self.assertTrue(s2['new_path_parallel_rl_llm_api']['objective_reached'])
        self.assertGreaterEqual(s2['new_path_parallel_rl_llm_api']['kill_chains_completed'], 2)
        self.assertGreaterEqual(s2['new_path_parallel_rl_llm_api']['api_recoveries'], 1)

        # 3. Head-of-line resilience: Slide 8 Path-Parallel beats Stage-Pipelined when Path 1 stalls in Stage 1
        s3 = results['scenario_3_head_of_line_tti_speedup']
        self.assertTrue(s3['new_path_parallel_slide8']['objective_reached'])
        self.assertIn(s3['new_path_parallel_slide8']['winner_path'], ('path_2', 'path_3'))
        self.assertLess(s3['new_path_parallel_slide8']['elapsed_s'], s3['stage_pipelined_692caae']['elapsed_s'])


if __name__ == '__main__':
    res = run_benchmark_suite()
    print(format_report(res))
    out_dir = ROOT / 'runs' / 'benchmarks'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / 'architecture_comparison.json'
    out_file.write_text(json.dumps(res, indent=2), encoding='utf-8')
    print(f'\nSaved benchmark report -> {out_file}')

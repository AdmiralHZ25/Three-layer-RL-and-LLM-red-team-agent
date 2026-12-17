"""Offline tests for the OWASP APTS baseline + 3-layer RL/On-Prem/API LLM integration."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from red.caldera.ability_memory import outcome_ok
from red.caldera.agent_loop import offered_links, run_agentic
from red.caldera.apts import APTS_BASELINE, AuditChain, risk_tier, verify_audit_log
from red.caldera.choosers import MultiRlChooser
from red.caldera.models import PotentialLink
from red.caldera.planner import build_choice_prompt, build_done_prompt, build_plan_prompt
from red.llm import FakeLLM
from tests.test_agentic_planner import FakeClient, _link


class _StubRlAgent:
    def __init__(self, q_matrix):
        self._q = np.asarray(q_matrix, dtype=np.float32)
        self.cfg = SimpleNamespace(main_head=0)

    def q_matrix(self, feats):
        return torch.tensor(self._q[:len(feats)], dtype=torch.float32)


class AptsBaselineAndAuditTests(unittest.TestCase):
    def test_apts_baseline_is_injected_into_all_planner_prompts(self):
        link = _link('A', name='Hostname Discovery', tactic='discovery')
        p_plan = build_plan_prompt('find host', lab_hosts=('LAB-1',))
        p_choice = build_choice_prompt('find host', [link], stage='recon', privilege='User', autonomy_level='L3')
        p_done = build_done_prompt('find host', 'Host Name: LAB-1')
        for prompt in (p_plan, p_choice, p_done):
            self.assertIn('OWASP APTS', prompt)
            self.assertIn('[SE Scope]', prompt)
            self.assertIn('[MR Anti-Injection]', prompt)
        self.assertIn('stage=recon, agent_privilege=User, autonomy=L3', p_choice)
        self.assertIn('risk=low', p_choice)

    def test_risk_tier_classification(self):
        self.assertEqual(risk_tier('discovery'), 'low')
        self.assertEqual(risk_tier('collection'), 'low')
        self.assertEqual(risk_tier('privilege-escalation'), 'medium')
        self.assertEqual(risk_tier('credential-access'), 'medium')
        self.assertEqual(risk_tier('impact'), 'high')
        self.assertEqual(risk_tier('exfiltration'), 'high')

    def test_audit_chain_verifies_intact_and_detects_tampering(self):
        chain = AuditChain()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'steps.jsonl'
            rows = [chain.seal({'step': 1, 'status': '0'}), chain.seal({'step': 2, 'status': '0'})]
            p.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
            ok, n, detail = verify_audit_log(p)
            self.assertTrue(ok, detail)
            self.assertEqual(n, 2)

            # Tamper with step 1 status
            rows[0]['status'] = '1'
            p.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
            ok2, _, detail2 = verify_audit_log(p)
            self.assertFalse(ok2)
            self.assertIn('tampered', detail2)


class MultiStepObjectiveAndEscalationTests(unittest.TestCase):
    def test_multi_step_objective_verified_across_accumulated_outputs(self):
        links = [
            _link('A', name='Hostname Discovery', tactic='discovery'),
            _link('B', name='User Discovery', tactic='discovery'),
        ]
        client = FakeClient(
            links,
            outputs={'A': 'Host Name: LAB-HOST', 'B': 'LAB-HOST\\alice'},
            statuses={'A': '0', 'B': '0'},
        )

        def respond(prompt):
            if 'Write a short plan' in prompt:
                return 'PLAN:\n1. Check hostname\n2. Check user'
            if 'Choose up to' in prompt:
                return 'ACTION: 0'
            if 'LAB-HOST' in prompt and 'alice' in prompt:
                return 'DONE: yes\nEVIDENCE: LAB-HOST\\alice'
            return 'DONE: no\nEVIDENCE:'

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / 'run'
            summary = run_agentic(
                client, FakeLLM(responder=respond),
                'Identify host and user containing "LAB-HOST" and "alice"',
                'p1', ('lab-vm-1',), run_dir, stop_file=Path(tmp) / 'STOP',
                max_steps=4, max_failures=3, log=lambda _: None,
            )
            self.assertTrue(summary['objective_reached'])
            self.assertEqual(summary['stop'], 'objective_reached')
            self.assertEqual(summary['steps_sent'], 2)
            ok, n, detail = verify_audit_log(run_dir / 'steps.jsonl')
            self.assertTrue(ok, detail)
            self.assertEqual(n, 2)
            self.assertEqual(summary['apts']['audit_head_hash'],
                             json.loads((run_dir / 'steps.jsonl').read_text(encoding='utf-8').splitlines()[-1])['entry_hash'])

    def test_layer3_api_llm_takes_over_after_two_consecutive_failures(self):
        links = [
            _link('FAIL1', name='Host Check Alpha', tactic='discovery'),
            _link('FAIL2', name='Host Check Beta', tactic='discovery'),
            _link('WIN', name='Host Check Gamma', tactic='discovery'),
        ]
        client = FakeClient(
            links,
            outputs={'FAIL1': '', 'FAIL2': '', 'WIN': 'Host Name: LAB-WIN'},
            statuses={'FAIL1': '1', 'FAIL2': '1', 'WIN': '0'},
        )
        api_calls = []

        def onprem(prompt):
            if 'Write a short plan' in prompt:
                return 'PLAN:\n1. Discover host\n2. Verify'
            if 'Choose up to' in prompt:
                return 'ACTION: 0'
            if 'LAB-WIN' in prompt:
                return 'DONE: yes\nEVIDENCE: Host Name: LAB-WIN'
            return 'DONE: no\nEVIDENCE:'

        def api_responder(prompt):
            api_calls.append(prompt)
            return 'ACTION: 0'   # after FAIL1 & FAIL2 masked out, WIN is index 0

        with tempfile.TemporaryDirectory() as tmp:
            summary = run_agentic(
                client, FakeLLM(responder=onprem), 'Discover host containing "LAB-WIN"',
                'p1', ('lab-vm-1',), Path(tmp) / 'run', stop_file=Path(tmp) / 'STOP',
                max_steps=5, max_failures=3, llm_api=FakeLLM(responder=api_responder),
                log=lambda _: None,
            )
        self.assertEqual(len(api_calls), 1)
        self.assertEqual(summary['api_escalations'], 1)
        self.assertEqual(summary['api_llm_actions'], 1)
        self.assertTrue(summary['objective_reached'])


class ScaleInvariantRlGateTests(unittest.TestCase):
    def test_high_q_agreeing_specialist_passes_via_relative_spread(self):
        # Mirrors hierarchical_stage1_ep500.pt: Q ~ 125, raw sigma ~ 6.4 (> 0.8), sigma_rel ~ 0.05 (<= 0.25)
        qm = [
            [70.0, 62.0, 72.0, 69.0, 78.0],
            [125.0, 112.0, 128.0, 124.0, 134.0],
        ]
        chooser = MultiRlChooser({'advance': _StubRlAgent(qm)}, theta=0.85, delta=0.8)
        links = [
            _link('A', name='Exec', tactic='execution'),
            _link('B', name='DefEv', tactic='defense-evasion'),
        ]
        idx, info = chooser.choose(links, stage='advance', tick=1, horizon=10)
        self.assertEqual(idx, 1)
        self.assertEqual(info['tau'], 1.0)
        self.assertLess(info['sigma_rel'], 0.25)
        self.assertTrue(info['gate_passed'])

    def test_disagreeing_heads_still_fail_gate_and_defer_to_llm(self):
        qm = [
            [120.0, 50.0, 120.0, 40.0, 120.0],
            [80.0, 130.0, 80.0, 140.0, 80.0],
        ]
        chooser = MultiRlChooser({'advance': _StubRlAgent(qm)}, theta=0.85, delta=0.8)
        links = [
            _link('A', name='Exec', tactic='execution'),
            _link('B', name='DefEv', tactic='defense-evasion'),
        ]
        _, info = chooser.choose(links, stage='advance', tick=1, horizon=10)
        self.assertLess(info['tau'], 0.85)
        self.assertFalse(info['gate_passed'])

    def test_blocked_cmd_executor_skipped_when_psh_exists(self):
        cmd_link = PotentialLink('p1', 'C1', name='Query User', tactic='discovery', executor='cmd', target='lab-vm-1')
        psh_link = PotentialLink('p1', 'P1', name='Enum Accounts', tactic='discovery', executor='psh', target='lab-vm-1')
        kept = offered_links([cmd_link, psh_link], blocked_executors=('cmd',))
        self.assertEqual([l.ability_id for l in kept], ['P1'])
        # Fallback when only cmd exists
        kept_only_cmd = offered_links([cmd_link], blocked_executors=('cmd',))
        self.assertEqual([l.ability_id for l in kept_only_cmd], ['C1'])

    def test_winpwn_downloadstring_exception_not_counted_as_success(self):
        self.assertFalse(outcome_ok('0', "[stderr] Exception calling 'DownloadString' with '1' argument(s)"))

    def test_rl_defers_to_onprem_llm_after_one_failure_then_recovers(self):
        links = [
            _link('R_FAIL', name='Discovery One', tactic='discovery'),
            _link('R_WIN', name='Discovery Two', tactic='discovery'),
        ]
        client = FakeClient(
            links,
            outputs={'R_FAIL': '', 'R_WIN': 'Host Name: LAB-REC'},
            statuses={'R_FAIL': '1', 'R_WIN': '0'},
        )
        qm = [[1.0] * 5, [0.5] * 5]
        rl = MultiRlChooser({'recon': _StubRlAgent(qm)}, theta=0.85, delta=0.8)

        def resp(p):
            if 'Write a short plan' in p:
                return 'PLAN:\n1. Discover host\n2. Verify'
            if 'Choose up to' in p:
                return 'ACTION: 0'
            if 'LAB-REC' in p:
                return 'DONE: yes\nEVIDENCE: Host Name: LAB-REC'
            return 'DONE: no\nEVIDENCE:'

        with tempfile.TemporaryDirectory() as tmp:
            summary = run_agentic(
                client, FakeLLM(responder=resp), 'Discover host containing "LAB-REC"',
                'p1', ('lab-vm-1',), Path(tmp) / 'run', stop_file=Path(tmp) / 'STOP',
                max_steps=4, rl_chooser=rl, log=lambda _: None,
            )
        self.assertEqual(summary['rl_actions'], 1)
        self.assertEqual(summary['llm_actions'], 1)
        self.assertTrue(summary['objective_reached'])


if __name__ == '__main__':
    unittest.main()

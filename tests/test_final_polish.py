"""Offline tests for final polish: host-security command guardrail, safe impact YAML, stage strategy, and combined summary."""
import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

from red.caldera.agent_loop import offered_links
from red.caldera.mcp_server import DEFAULT_ASSIGNMENTS, SharedMemoryHub
from red.caldera.mission import DEFAULT_MISSION
from red.caldera.multi_agent import run_multi_agentic
from red.caldera.planner import build_choice_prompt
from red.caldera.models import PotentialLink
from red.llm import FakeLLM
import run_menu
from tests.test_agentic_planner import FakeClient, _link

ROOT = Path(__file__).resolve().parents[1]


class HostSecurityGuardrailTests(unittest.TestCase):
    def test_blocks_defender_tampering_even_under_neutral_name_and_base64(self):
        plain_bad = PotentialLink(
            'p1', 'D1', name='PowerDump Registry Check', tactic='credential-access', executor='psh',
            command='Set-MpPreference -DisableRealtimeMonitoring $true', target='lab-vm-1',
        )
        b64_cmd = base64.b64encode(b'Add-MpPreference -ExclusionPath C:\\').decode()
        b64_bad = PotentialLink(
            'p1', 'D2', name='Neutral Tool', tactic='defense-evasion', executor='psh',
            command=b64_cmd, target='lab-vm-1',
        )
        log_clear = PotentialLink(
            'p1', 'D3', name='Cleanup', tactic='defense-evasion', executor='psh',
            command='wevtutil cl Security', target='lab-vm-1',
        )
        safe = PotentialLink(
            'p1', 'S1', name='Safe Lab Impact Proof', tactic='impact', executor='psh',
            command='Write-Output "RED_AGENT_IMPACT_PROOF"', target='lab-vm-1',
        )
        kept = offered_links([plain_bad, b64_bad, log_clear, safe])
        self.assertEqual([l.ability_id for l in kept], ['S1'])


class SafeImpactYamlAndStrategyTests(unittest.TestCase):
    def test_safe_lab_impact_yaml_loads_and_passes_offered_links(self):
        yml_path = ROOT / 'docs' / 'lab_safe_impact_abilities.yml'
        abilities = yaml.safe_load(yml_path.read_text(encoding='utf-8'))
        self.assertEqual(len(abilities), 3)
        links = []
        for ab in abilities:
            psh = ab['platforms']['windows']['psh']
            links.append(PotentialLink(
                'p1', ab['id'], name=ab['name'], tactic=ab['tactic'],
                technique_id=ab['technique']['attack_id'], executor='psh',
                command=psh['command'], target='lab-vm-1', platform='windows',
            ))
        kept = offered_links(links, blocked_executors=('cmd',))
        self.assertEqual(len(kept), 3)

    def test_choice_prompt_includes_stage_strategy(self):
        link = _link('I1', name='Safe Lab Impact Proof', tactic='impact')
        p = build_choice_prompt(DEFAULT_MISSION, [link], stage='impact', privilege='Elevated', autonomy_level='L3')
        self.assertIn('reversible lab proof-of-impact', p)


class CombinedParallelSummaryTests(unittest.TestCase):
    def test_parallel_run_writes_combined_summary_with_milestones_and_audit(self):
        links = [
            _link('R1', name='Hostname Discovery', tactic='discovery'),
            _link('A1', name='Privilege Escalation Token', tactic='privilege-escalation'),
            _link('I1', name='Safe Lab Impact Proof - Write Reversible Verification Marker', tactic='impact'),
        ]
        outputs = {
            'R1': 'Host Name: WIN-LAB-01',
            'A1': 'Elevated Administrator token acquired',
            'I1': 'RED_AGENT_IMPACT_PROOF host=WIN-LAB-01 user=victim',
        }
        statuses = {'R1': '0', 'A1': '0', 'I1': '0'}

        def resp(p):
            if 'Write a short plan' in p:
                return 'PLAN:\n1. Discover host\n2. Escalate and verify safe impact'
            if 'Choose up to' in p:
                return 'ACTION: 0'
            return 'DONE: no\nEVIDENCE:'

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'parallel'
            res = run_multi_agentic(
                make_client=lambda: FakeClient(links, outputs=outputs, statuses=statuses),
                llm=FakeLLM(responder=resp),
                tasks=[(DEFAULT_MISSION, 'paw-1')] * 3,
                lab_hosts=('lab-vm-1',),
                base_run_dir=base,
                stop_file=Path(tmp) / 'STOP',
                max_steps=4,
                make_rl_chooser=run_menu._load_rl_chooser,
                tactic_assignments=list(DEFAULT_ASSIGNMENTS),
                path_stages=['recon', 'advance', 'impact'],
                hub=SharedMemoryHub(),
                log=lambda _: None,
            )
            combined_path = base / 'summary.json'
            self.assertTrue(combined_path.exists())
            combined = json.loads(combined_path.read_text(encoding='utf-8'))
            self.assertEqual(combined['winner'], 2)
            self.assertTrue(combined['objective_reached'])
            self.assertEqual(combined['highest_milestone'], 'M4')
            self.assertGreaterEqual(combined['rl_actions'], 3)
            self.assertTrue(combined['audit_all_valid'])
            self.assertTrue(combined['hub_stopped'])
            self.assertEqual(res['summary']['highest_milestone'], 'M4')


if __name__ == '__main__':
    unittest.main()

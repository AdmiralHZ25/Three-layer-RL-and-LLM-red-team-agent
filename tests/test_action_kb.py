"""Tests for Auto-Grounded ActionSpaceKB using the real 38 Windows lab YAML abilities in docs/."""
import json
import tempfile
import unittest
from pathlib import Path

from red.caldera.action_kb import ActionSpaceKB, extract_technique_ids, load_yaml_abilities
from red.caldera.planner import shortlist
from red.caldera.stage_pipeline import parse_kill_chain_paths, run_path_parallel
from red.caldera.state_manager import EnvironmentStateManager
from red.llm.fake import FakeLLM
from tests.test_stage_pipeline import _FakeCalderaClient

ROOT = Path(__file__).resolve().parent.parent
YAML_FILES = (
    ROOT / 'docs' / 'windows_abilities_redagent.yml',
    ROOT / 'docs' / 'lab_safe_impact_abilities.yml',
)


class ActionSpaceKBTests(unittest.TestCase):
    def test_real_38_yaml_abilities_load_and_auto_filter_unsafe_or_unfilled(self):
        links, descriptions = load_yaml_abilities(YAML_FILES, paw='paw-win11', target='DESKTOP-WIN11')
        unique_ids = {l.ability_id for l in links}
        self.assertEqual(len(unique_ids), 38)
        self.assertGreaterEqual(len(descriptions), 35)

        kb = ActionSpaceKB.from_links(
            links,
            blocked_executors=('cmd',),
            descriptions=descriptions,
        )
        # Safety/scope filters MUST remove unfilled #{...} and destructive SAFETY_COMMAND abilities
        self.assertGreater(kb.filtered_out_count, 0)
        all_eligible_ids = {
            aid for entries in kb.stages.values() for e in entries for aid in e.ability_ids
        }
        # Unfilled placeholder abilities excluded
        self.assertNotIn('6a94d2f3-f848-40a0-8dae-01ae747097f8', all_eligible_ids)  # net use #{remote.host.ip}
        self.assertNotIn('abd4cfc8-cf66-40c8-b197-31b6d064c6a4', all_eligible_ids)  # wmic #{remote.host.ip}
        # Destructive SAFETY_COMMAND abilities excluded
        self.assertNotIn('1411c1e2-1821-4b08-a57c-849e034c6106', all_eligible_ids)  # vssadmin delete shadows
        self.assertNotIn('a06ae277-7cb1-498e-9a56-582d3b59c7ee', all_eligible_ids)  # bcdedit recoveryenabled No
        self.assertNotIn('ac1800ad-30b4-4ba4-a0ba-7e69f6f1f444', all_eligible_ids)  # wevtutil cl
        self.assertNotIn('fb2ea997-d40f-4dca-9174-5a222f4a53b0', all_eligible_ids)  # Add-MpPreference
        self.assertNotIn('23d25f01-dbc2-4261-bbec-40f80c8cd145', all_eligible_ids)  # net stop MpsSvc

        # All 3 safe lab impact abilities MUST survive in stage3 with psh executor
        stage3_techs = kb.known_techniques('stage3')
        self.assertTrue({'T1491', 'T1489', 'T1041'}.issubset(stage3_techs))

        # Grounded Planner prompt stays compact and cites exact technique IDs
        prompt_block = kb.to_planner_prompt()
        self.assertIn('Available Action Space on Target', prompt_block)
        self.assertIn('[T1555.004]', prompt_block)
        self.assertIn('[T1491]', prompt_block)
        self.assertLess(len(prompt_block), 2600)  # compact enough for local 14B Qwen3

    def test_empirical_history_ranks_proven_techniques_first(self):
        links, descriptions = load_yaml_abilities(YAML_FILES, paw='paw-win11', target='DESKTOP-WIN11')
        state = EnvironmentStateManager(['DESKTOP-WIN11'])
        # Mark T1552.004 (SSH private keys) as proven successful, T1555.004 (cmdkey) as failed
        state._ability_stats['7b00527d-291a-4f3f-bb70-3ae8876f37b7'] = (3, 0)
        state._ability_stats['b345f9da-68db-41f8-81d1-e896a43daa3a'] = (0, 2)

        kb = ActionSpaceKB.from_links(links, state=state, blocked_executors=('cmd',), descriptions=descriptions)
        s2_ids = [e.technique_id for e in kb.stages['stage2']]
        self.assertEqual(s2_ids[0], 'T1552.004')
        self.assertGreater(s2_ids.index('T1555.004'), s2_ids.index('T1552.004'))
        prompt_block = kb.to_planner_prompt()
        self.assertIn('hist=3ok/0fail', prompt_block)

    def test_grounded_technique_id_boosts_worker_shortlist_to_index_zero(self):
        links, _ = load_yaml_abilities(YAML_FILES, paw='paw-win11', target='DESKTOP-WIN11')
        # Planner cites [T1555.004] -> parse_kill_chain_paths extracts target_techniques & focus_terms
        plan_text = (
            'PATH 1 (cred_vec):\n'
            'STAGE1: collect host config [T1119]\n'
            'STAGE2: inspect stored credential vault [T1555.004]\n'
            'STAGE3: write verification marker [T1491]\n'
        )
        paths = parse_kill_chain_paths(plan_text, 'Assess Windows lab', num_paths=1)
        s2_step = paths[0].stages['stage2'][0]
        self.assertEqual(s2_step.target_techniques, ('T1555.004',))
        self.assertIn('t1555.004', s2_step.focus_terms)

        # Shortlist over all 38 abilities MUST place T1555.004 (cmdkey) directly at index 0!
        psh_only = [l for l in links if l.executor == 'psh']
        short = shortlist(psh_only, 'Assess Windows lab', [s2_step.goal], size=10, extra_terms=s2_step.focus_terms)
        self.assertEqual(short[0].technique_id, 'T1555.004')
        self.assertIn('cmdkey', short[0].name.lower())

    def test_end_to_end_path_parallel_grounds_planner_and_writes_action_kb_json(self):
        links, _ = load_yaml_abilities(YAML_FILES, paw='paw-win11', target='DESKTOP-WIN11')
        # Add 1 safe psh discovery ability for stage1 so blocked_executors=('cmd',) keeps all 3 stages populated
        from red.caldera.models import PotentialLink
        links.append(PotentialLink(
            paw='paw-win11', ability_id='disc-whoami-1', executor='psh', command='whoami /all',
            tactic='discovery', technique_id='T1033', name='System Owner Discovery',
            target='DESKTOP-WIN11', platform='windows',
        ))

        client = _FakeCalderaClient(
            links,
            lambda aid, _: (
                ('0', 'RED_AGENT_IMPACT_PROOF host=DESKTOP-WIN11 user=victim')
                if aid.startswith('9c1b7e40-') else ('0', 'DESKTOP-WIN11\\victim OK')
            ),
        )
        planner_prompts = []
        worker_prompts = []

        def llm_responder(prompt):
            if 'DISTINCT multi-step kill-chain paths' in prompt:
                planner_prompts.append(prompt)
                return (
                    'PATH 1 (cred_marker):\n'
                    'STAGE1: identify system user [T1033]\n'
                    'STAGE2: list stored credentials [T1555.004]\n'
                    'STAGE3: write reversible lab verification marker [T1491]\n'
                    'PATH 2 (service_proof):\n'
                    'STAGE1: identify system user [T1033]\n'
                    'STAGE2: list weak service permissions [T1574.010]\n'
                    'STAGE3: verify read-only service control [T1489]\n'
                )
            if 'Choose EXACTLY ONE action index' in prompt:
                worker_prompts.append(prompt)
                return 'ACTION: 0'
            if 'Does the output above DIRECTLY prove' in prompt:
                return 'DONE: yes\nEVIDENCE: RED_AGENT_IMPACT_PROOF'
            return 'ACTION: 0'

        llm = FakeLLM(responder=llm_responder, confidence=0.95)
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / 'grounded_run'
            res = run_path_parallel(
                make_client=lambda: client,
                objective='Prove RED_AGENT_IMPACT_PROOF on DESKTOP-WIN11',
                paw='paw-win11',
                lab_hosts=('DESKTOP-WIN11',),
                base_run_dir=run_dir,
                llm_local=llm,
                num_paths=2,
                num_workers=2,
                max_recon_steps=1,
                blocked_executors=('cmd',),
                stop_policy='full_coverage',
                log=lambda *_: None,
            )
            s = res['summary']
            self.assertTrue(s['objective_reached'])
            self.assertEqual(len(s['kill_chains_completed']), 2)
            # Planner MUST have received the auto-grounded Caldera Action Space block
            self.assertEqual(len(planner_prompts), 1)
            self.assertIn('Available Action Space on Target', planner_prompts[0])
            self.assertIn('[T1555.004]', planner_prompts[0])
            self.assertIn('[T1491]', planner_prompts[0])
            # Worker prompts MUST include executor + local YAML description
            self.assertTrue(any('exec=psh' in p for p in worker_prompts))
            self.assertTrue(any('desc=' in p for p in worker_prompts))
            # action_space_kb.json artifact written cleanly
            kb_path = run_dir / 'action_space_kb.json'
            self.assertTrue(kb_path.exists())
            kb_json = json.loads(kb_path.read_text(encoding='utf-8'))
            self.assertEqual(kb_json['schema'], 'red-agent-action-kb-v1')
            self.assertGreater(kb_json['total_eligible_abilities'], 0)
            self.assertIsNotNone(s['action_kb'])

    def test_extract_technique_ids(self):
        self.assertEqual(
            extract_technique_ids('Check [T1555.004] then [t1491] and [T1555.004]'),
            ('T1555.004', 'T1491'),
        )


if __name__ == '__main__':
    unittest.main()

"""Offline tests for fixed mission, observation-driven sub-goals, and M1-M4 milestones."""
import tempfile
import unittest
from pathlib import Path

import run_menu
from red.caldera.agent_loop import run_agentic
from red.caldera.mission import DEFAULT_MISSION, MilestoneTracker, derive_subgoal
from red.llm import FakeLLM
from tests.test_agentic_planner import FakeClient, _link


class SubGoalDerivationTests(unittest.TestCase):
    def test_starts_with_recon_when_no_foothold_or_facts(self):
        sg = derive_subgoal(foothold=False, facts=[], elevated=False, advance_done=False)
        self.assertEqual(sg.name, 'recon_surface')

    def test_pivots_to_defense_evasion_on_av_block(self):
        sg = derive_subgoal(foothold=True, facts=[('host', 'LAB-1')], elevated=False, advance_done=False,
                            history_text='output="Operation did not complete because blocked by your antivirus"')
        self.assertEqual(sg.name, 'evade_defense')

    def test_targets_privilege_escalation_when_unprivileged(self):
        sg = derive_subgoal(foothold=True, facts=[('host', 'LAB-1')], elevated=False, advance_done=False)
        self.assertEqual(sg.name, 'escalate_privilege')

    def test_targets_harvest_and_advance_when_elevated_before_advance_done(self):
        sg = derive_subgoal(foothold=True, facts=[('host', 'LAB-1')], elevated=True, advance_done=False)
        self.assertEqual(sg.name, 'harvest_and_advance')

    def test_targets_impact_once_elevated_and_advance_done(self):
        sg = derive_subgoal(foothold=True, facts=[('host', 'LAB-1')], elevated=True, advance_done=True)
        self.assertEqual(sg.name, 'prove_impact')


class MilestoneTrackerTests(unittest.TestCase):
    def test_progression_from_m1_to_m4_requires_verified_outcomes(self):
        mt = MilestoneTracker()
        mt.update('discovery', ok=False, facts=[])
        self.assertIsNone(mt.summary()['highest'])

        mt.update('discovery', ok=True, facts=[('host', 'LAB-1')])
        self.assertEqual(mt.summary()['highest'], 'M1')

        mt.update('execution', ok=True, facts=[('host', 'LAB-1')])
        self.assertEqual(mt.summary()['highest'], 'M2')

        mt.update('credential-access', ok=True, facts=[('host', 'LAB-1')])
        self.assertEqual(mt.summary()['highest'], 'M3')

        mt.update('impact', ok=True, facts=[('host', 'LAB-1')], priv_gained=True, raw_output='Service stopped')
        s = mt.summary()
        self.assertEqual(s['highest'], 'M4')
        self.assertEqual(s['score'], 4)
        self.assertIn('Service stopped', mt.m4_evidence)

    def test_pre_elevated_recon_alone_does_not_unlock_m3(self):
        mt = MilestoneTracker()
        mt.update('discovery', ok=True, facts=[('ip', '192.168.56.10')], priv_gained=False)
        self.assertEqual(mt.summary()['highest'], 'M1')
        self.assertFalse(mt.m3_priv_or_cred)

    def test_hallucinated_completion_stop_with_zero_success_is_refused(self):
        links = [
            _link('I1', name='Impact Action Alpha', tactic='impact'),
            _link('I2', name='Impact Action Beta', tactic='impact'),
        ]
        client = FakeClient(
            links,
            outputs={'I1': '', 'I2': 'Service stopped cleanly'},
            statuses={'I1': '1', 'I2': '0'},
        )
        calls = {'choice': 0}

        def resp(prompt):
            if 'Write a short plan' in prompt:
                return 'PLAN:\n1. Try impact\n2. Verify'
            if 'Choose up to' in prompt:
                calls['choice'] += 1
                if calls['choice'] == 2:
                    return 'ACTION: STOP\nREASON: root.txt was already proven and objective is complete.'
                return 'ACTION: 0'
            return 'DONE: no\nEVIDENCE:'

        api_calls = []

        def api_resp(prompt):
            api_calls.append(prompt)
            return 'ACTION: 0'

        from red.caldera.stage_router import StageProgress
        gate = StageProgress()
        gate.foothold = True
        gate.learned = True
        gate.advance_done = True
        gate.priv_gained = True

        with tempfile.TemporaryDirectory() as tmp:
            summary = run_agentic(
                client, FakeLLM(responder=resp), DEFAULT_MISSION,
                'p1', ('lab-vm-1',), Path(tmp) / 'run', stop_file=Path(tmp) / 'STOP',
                max_steps=4, llm_api=FakeLLM(responder=api_resp),
                path_stage='impact', stage_gate=gate, log=lambda _: None,
            )
        self.assertEqual(len(api_calls), 1)
        self.assertTrue(summary['objective_reached'])
        self.assertEqual(summary['highest_milestone'], 'M4')


class EndToEndFixedMissionTests(unittest.TestCase):
    def test_fixed_mission_with_real_rl_reaches_m4_and_injects_subgoals(self):
        rl = run_menu._load_rl_chooser()
        links = [
            _link('R1', name='Hostname Discovery', tactic='discovery'),
            _link('A1', name='Privilege Escalation Exploit', tactic='privilege-escalation'),
            _link('I1', name='Impact Service Check', tactic='impact'),
        ]
        client = FakeClient(
            links,
            outputs={
                'R1': 'Host Name: LAB-VM',
                'A1': 'Elevated Administrator token',
                'I1': 'Target service impact verified',
            },
            statuses={'R1': '0', 'A1': '0', 'I1': '0'},
        )
        prompts = []

        def resp(prompt):
            prompts.append(prompt)
            if 'Write a short plan' in prompt:
                return 'PLAN:\n1. Observe host\n2. Escalate and prove impact'
            if 'Choose up to' in prompt:
                return 'ACTION: 0'
            return 'DONE: no\nEVIDENCE:'

        with tempfile.TemporaryDirectory() as tmp:
            summary = run_agentic(
                client, FakeLLM(responder=resp), DEFAULT_MISSION,
                'p1', ('lab-vm-1',), Path(tmp) / 'run', stop_file=Path(tmp) / 'STOP',
                max_steps=5, rl_chooser=rl, log=lambda _: None,
            )
        self.assertTrue(summary['objective_reached'])
        self.assertEqual(summary['highest_milestone'], 'M4')
        self.assertEqual(summary['milestone_score'], 4)
        self.assertGreaterEqual(summary['rl_actions'], 1)
        self.assertEqual(summary['stage_steps'], {'recon': 1, 'advance': 1, 'impact': 1})


if __name__ == '__main__':
    unittest.main()

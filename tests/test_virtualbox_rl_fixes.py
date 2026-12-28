"""Unit tests for the VirtualBox Sim-to-Real RL fixes:
1. CAGE-4-aligned reward scale, differentiated AV/timeout/access-denied penalties, and delayed +100 terminal replay credit.
2. Persistent AbilityMemory -> RL feature slot 18 (zero double-counting).
3. Cross-worker anti-duplication with graceful fallback on 1-ability catalogs.
4. Default calibrated general/ft checkpoint loading in run_menu._load_bootstrapped_dqn_agents().
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import run_menu
from red.caldera.ability_memory import AbilityMemory
from red.caldera.experience import CalderaExperienceRecorder
from red.caldera.models import PotentialLink
from red.caldera.state_manager import (
    ACCESS_DENIED_PENALTY,
    AV_BLOCK_PENALTY,
    EXEC_FAIL_PENALTY,
    MILESTONE_M1_BONUS,
    MILESTONE_M2_BONUS,
    MILESTONE_M3_BONUS,
    OBJECTIVE_PROVEN_BONUS,
    STEP_COST,
    STEP_SUCCESS_BONUS,
    TIMEOUT_PENALTY,
    EnvironmentStateManager,
)


def _mk_link(aid: str, tactic: str = 'discovery', name: str = '') -> PotentialLink:
    return PotentialLink(
        paw='win-vbox-01',
        ability_id=aid,
        executor='psh',
        command=f'echo {aid}',
        tactic=tactic,
        technique_id='T1082',
        name=name or aid,
        target='DESKTOP-WIN11',
        platform='windows',
    )


class VirtualBoxRLFixTests(unittest.TestCase):
    def test_aligned_rewards_one_time_milestones_and_delayed_terminal_credit(self):
        rec = CalderaExperienceRecorder(max_steps=10, heads=5)
        st = EnvironmentStateManager(['DESKTOP-WIN11'], experience_recorder=rec)
        feat = np.zeros(20, dtype=np.float32)

        # 1. First recon success -> +1.0 step + +5.0 one-time M1 milestone + STEP_COST
        v1 = st.evaluate_and_record(
            'path_1', 1, 'stage1', 's1_1', _mk_link('a1', 'discovery'), 'RL', '0', 'plain ok output',
            feature_vec=feat,
        )
        self.assertAlmostEqual(v1.reward, STEP_COST + STEP_SUCCESS_BONUS + MILESTONE_M1_BONUS, places=4)

        # 2. Second recon success -> NO duplicate M1 bonus (only +1.0 + STEP_COST)
        v2 = st.evaluate_and_record(
            'path_1', 1, 'stage1', 's1_2', _mk_link('a2', 'discovery'), 'RL', '0', 'another plain ok',
            feature_vec=feat,
        )
        self.assertAlmostEqual(v2.reward, STEP_COST + STEP_SUCCESS_BONUS, places=4)

        # 3. Privilege escalation success -> one-time M2 (+10) + M3 (+15)
        v3 = st.evaluate_and_record(
            'path_1', 1, 'stage2', 's2_1', _mk_link('a3', 'privilege-escalation'), 'RL', '0', 'elevated ok',
            feature_vec=feat, stage_completed=True,
        )
        self.assertAlmostEqual(
            v3.reward, STEP_COST + STEP_SUCCESS_BONUS + MILESTONE_M2_BONUS + MILESTONE_M3_BONUS, places=4,
        )

        # 4. Impact step recorded before verification (objective_proven=False)
        v4 = st.evaluate_and_record(
            'path_1', 1, 'stage3', 's3_1', _mk_link('a4', 'impact'), 'RL', '0', 'IMPACT_PROVEN',
            feature_vec=feat, objective_proven=False, done=False,
        )
        before_reward = rec.transitions[-1].reward
        self.assertFalse(rec.transitions[-1].done)

        # Delayed verification credits +100.0 + done=True ONCE (idempotent!)
        self.assertTrue(st.credit_objective_proven('path_1'))
        self.assertAlmostEqual(rec.transitions[-1].reward, before_reward + OBJECTIVE_PROVEN_BONUS, places=4)
        self.assertTrue(rec.transitions[-1].done)
        self.assertFalse(st.credit_objective_proven('path_1'))
        self.assertAlmostEqual(rec.transitions[-1].reward, before_reward + OBJECTIVE_PROVEN_BONUS, places=4)

    def test_differentiated_failure_penalties_for_av_timeout_denied_and_generic(self):
        st = EnvironmentStateManager(['DESKTOP-WIN11'])
        v_av = st.evaluate_and_record(
            'p1', 1, 'stage2', 's1', _mk_link('f_av', 'credential-access'), 'RL', '1',
            'This script contains malicious content and has been blocked by your antivirus software.',
        )
        v_to = st.evaluate_and_record(
            'p1', 1, 'stage2', 's2', _mk_link('f_to', 'execution'), 'RL', '124', 'Timeout reached',
        )
        v_dn = st.evaluate_and_record(
            'p1', 1, 'stage2', 's3', _mk_link('f_dn', 'privilege-escalation'), 'RL', '1', 'Access is denied',
        )
        v_gn = st.evaluate_and_record(
            'p1', 1, 'stage2', 's4', _mk_link('f_gn', 'discovery'), 'RL', '1', 'generic error',
        )
        self.assertAlmostEqual(v_av.reward, STEP_COST + AV_BLOCK_PENALTY, places=4)
        self.assertAlmostEqual(v_to.reward, STEP_COST + TIMEOUT_PENALTY, places=4)
        self.assertAlmostEqual(v_dn.reward, STEP_COST + ACCESS_DENIED_PENALTY, places=4)
        self.assertAlmostEqual(v_gn.reward, STEP_COST + EXEC_FAIL_PENALTY, places=4)

    def test_persistent_ability_memory_populates_rl_slot_18_without_double_counting(self):
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / 'ability_outcomes.json'
            # Simulate Run 1 outcomes saved to disk
            mem1 = AbilityMemory(path=mem_path)
            for _ in range(3):
                mem1.record('ab_good', 'Good Ability', '0', 'valid output')
            for _ in range(2):
                mem1.record('ab_bad', 'Bad Ability', '1', 'error output')

            # Simulate Run 2 loading persisted AbilityMemory into fresh EnvironmentStateManager
            mem2 = AbilityMemory(path=mem_path)
            st = EnvironmentStateManager(['DESKTOP-WIN11'], ability_memory=mem2)
            links = [_mk_link('ab_good'), _mk_link('ab_bad'), _mk_link('ab_unseen')]
            _, feats, _ = st.encode_rl_features(links, 'stage1', 'obj', 'goal', 'p1', 's1', 1, 10)
            self.assertAlmostEqual(float(feats[0, 18]), 1.0, places=4)
            self.assertAlmostEqual(float(feats[1, 18]), 0.0, places=4)
            self.assertAlmostEqual(float(feats[2, 18]), 0.5, places=4)

            # Record 1 live failure on ab_good -> 3 ok / 1 fail = 0.75 (NOT double-counted!)
            st.evaluate_and_record('p1', 1, 'stage1', 's1', links[0], 'RL', '1', 'failed once')
            self.assertEqual(st.ability_counts('ab_good'), (3, 1))
            _, feats2, _ = st.encode_rl_features([links[0]], 'stage1', 'obj', 'goal', 'p2', 's2', 2, 10)
            self.assertAlmostEqual(float(feats2[0, 18]), 0.75, places=4)

    def test_cross_worker_anti_duplication_and_single_candidate_fallback(self):
        st = EnvironmentStateManager(['DESKTOP-WIN11'])
        a1, a2, a3 = _mk_link('ab1'), _mk_link('ab2'), _mk_link('ab3')

        # Worker 1 claims ab1 in-flight -> Worker 2 skips ab1
        st.claim_ability('ab1')
        elig = st.filter_eligible_links([a1, a2, a3], 'path_2', 's1')
        self.assertEqual([l.ability_id for l in elig], ['ab2', 'ab3'])
        st.release_ability('ab1')

        # Worker 1 succeeds on ab1 -> Worker 2 prefers ab2/ab3
        st.evaluate_and_record('path_1', 1, 'stage1', 's1', a1, 'RL', '0', 'ok output')
        elig2 = st.filter_eligible_links([a1, a2, a3], 'path_2', 's1')
        self.assertEqual([l.ability_id for l in elig2], ['ab2', 'ab3'])

        # Graceful fallback when catalog only has ab1 -> does not starve Worker 2
        fallback = st.filter_eligible_links([a1], 'path_2', 's1')
        self.assertEqual([l.ability_id for l in fallback], ['ab1'])

    def test_default_bootstrapped_loader_uses_calibrated_general_across_stages(self):
        agents, theta, delta = run_menu._load_bootstrapped_dqn_agents()
        self.assertIsNotNone(agents)
        self.assertEqual(set(agents.keys()), {'general', 'stage1', 'stage2', 'stage3'})
        self.assertIs(agents['stage1'], agents['general'])
        self.assertIs(agents['stage2'], agents['general'])
        self.assertIs(agents['stage3'], agents['general'])
        self.assertGreater(theta, 0.0)
        self.assertGreater(delta, 0.0)


if __name__ == '__main__':
    unittest.main()

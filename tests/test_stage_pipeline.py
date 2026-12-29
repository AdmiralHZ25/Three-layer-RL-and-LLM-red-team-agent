"""End-to-end offline tests for the redesigned Stage-Pipelined RED_AGENT architecture:
  1. Pure Bootstrapped DQN target updates (Osband et al. 2016) vs DDQN + retrain compatibility.
  2. Ollama native logprobs confidence parsing and Local LLM Confidence Gate.
  3. Observation & Shared State Manager (real 20-dim RL state vectors, error propagation, replay buffer).
  4. Exact per-step if/else Worker escalation (RL -> Local LLM -> API LLM with max_retry -> Step Failed).
  5. Concurrent Stage-Pipelined execution (Path 1..3 across Stage 1..3, Failure Feedback Re-plan, First-Win).
"""
import contextlib
import json
import math
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import torch

from red.agents.confidence import ConfidenceGate
from red.agents.rl import (
    BootstrappedDQNAgent,
    MultiHeadDDQNAgent,
    multihead_bootstrapped_dqn_targets,
    multihead_double_dqn_targets,
)
from red.agents.settings import MultiHeadConfig
from red.caldera.experience import CalderaExperienceRecorder
from red.caldera.models import PotentialLink
from red.caldera.retrain import retrain
from red.caldera.stage_pipeline import (
    ApiLLMSelector,
    BootstrappedDQNSelector,
    KillChainPath,
    KillChainStep,
    LocalLLMSelector,
    PathWorker,
    StageWorker,
    TechniqueAgentPool,
    is_api_refusal,
    parse_kill_chain_paths,
    run_path_parallel,
    run_stage_pipelined,
)
from red.caldera.state_manager import EnvironmentStateManager
from red.llm.fake import FakeLLM
from red.llm.ollama import OllamaClient, decision_token_confidence


# ---------------------------------------------------------------------------
# Offline Test Doubles (No network, no live Caldera/Ollama)
# ---------------------------------------------------------------------------

def _mk_link(aid, name, tactic, technique='T1082', target='DESKTOP-37SB23V', privilege=''):
    return PotentialLink(
        paw='paw-win10',
        ability_id=aid,
        executor='psh',
        command='Write-Output ok',
        tactic=tactic,
        technique_id=technique,
        name=name,
        target=target,
        platform='windows',
        privilege=privilege,
    )


class _StubQAgent:
    """Deterministic K-head Q-value stub for testing Bootstrapped DQN Confidence Gate branches."""

    def __init__(self, rows_fn, heads=5, main_head=0):
        self.rows_fn = rows_fn
        self.cfg = type('Cfg', (), {'heads': heads, 'main_head': main_head})()
        self.seen_features = []

    def q_matrix(self, features):
        arr = np.asarray(features, dtype=np.float32)
        self.seen_features.append(arr.copy())
        return torch.as_tensor(self.rows_fn(arr), dtype=torch.float32)


class _FakeCalderaClient:
    """Thread-safe in-memory Caldera + Windows Victim simulator."""

    def __init__(self, links, outcomes_fn, delay_s=0.0):
        self._links = list(links)
        self._outcomes_fn = outcomes_fn   # callable(ability_id, call_count) -> (status, output)
        self._delay_s = delay_s
        self._lock = threading.Lock()
        self._counter = 0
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
            self._counter += 1
            lid = f'link-{self._counter}'
            count = sum(1 for a in self.submitted if a == link.ability_id) + 1
            self.submitted.append(link.ability_id)
        if self._delay_s > 0:
            time.sleep(self._delay_s)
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


# ---------------------------------------------------------------------------
# 1. Bootstrapped DQN (Pure DQN Target vs DDQN)
# ---------------------------------------------------------------------------

class BootstrappedDQNTests(unittest.TestCase):
    def test_bootstrapped_dqn_target_uses_target_net_max_not_online_argmax(self):
        # Construct toy online & target nets where online picks candidate 0, target max is candidate 1
        class FixedNet:
            num_heads = 2

            def __init__(self, table):
                self.table = torch.tensor(table, dtype=torch.float32)

            def __call__(self, x):
                # x has shape [M, D]; return rows from table[:M]
                return self.table[:x.shape[0]]

        online = FixedNet([[10.0, 10.0], [1.0, 1.0]])   # online argmax = idx 0
        target = FixedNet([[2.0, 3.0], [8.0, 9.0]])     # target max = idx 1 (8, 9); target@online_argmax = (2, 3)

        rewards = torch.tensor([1.0])
        next_feats = torch.zeros((1, 2, 20), dtype=torch.float32)
        next_mask = torch.tensor([[True, True]])
        dones = torch.tensor([False])
        durations = torch.tensor([1.0])
        gamma = 0.5

        y_dqn = multihead_bootstrapped_dqn_targets(target, rewards, next_feats, next_mask, dones, durations, gamma)
        y_ddqn = multihead_double_dqn_targets(online, target, rewards, next_feats, next_mask, dones, durations, gamma)

        # Bootstrapped DQN: 1 + 0.5 * [8, 9] = [5.0, 5.5]
        np.testing.assert_allclose(y_dqn.numpy(), [[5.0, 5.5]], rtol=1e-5)
        # Double DQN:       1 + 0.5 * [2, 3] = [2.0, 2.5]
        np.testing.assert_allclose(y_ddqn.numpy(), [[2.0, 2.5]], rtol=1e-5)

    def test_bootstrapped_dqn_agent_trains_saves_loads_and_retrains(self):
        cfg = MultiHeadConfig(heads=5, bootstrap_p=0.5, batch_size=4, warmup=4, seed=7, target_mode='dqn')
        agent = BootstrappedDQNAgent(cfg)
        self.assertEqual(agent.cfg.target_mode, 'dqn')
        self.assertIn(agent.sample_head(), range(5))

        rec = CalderaExperienceRecorder(max_steps=10, heads=5, bootstrap_p=0.5, seed=7)
        rng = np.random.default_rng(7)
        for _ in range(16):
            f = rng.random(20).astype(np.float32)
            nxt = rng.random((2, 20)).astype(np.float32)
            rec.record_transition(f, reward=1.5, next_features=nxt, done=False)

        with tempfile.TemporaryDirectory() as tmp:
            exp_path = Path(tmp) / 'exp.npz'
            ckpt_path = Path(tmp) / 'bdqn.pt'
            rec.save(exp_path)
            stats = retrain(agent, [exp_path], n_steps=10, log=lambda *_: None)
            self.assertEqual(stats['steps_run'], 10)
            self.assertIsNotNone(stats['final_loss'])
            agent.save(ckpt_path)

            loaded = BootstrappedDQNAgent.load(ckpt_path)
            self.assertIsInstance(loaded, BootstrappedDQNAgent)
            self.assertEqual(loaded.cfg.target_mode, 'dqn')
            d = loaded.decide(rng.random((3, 20)).astype(np.float32), ConfidenceGate(0.8, 0.8))
            self.assertIn(d['action'], (0, 1, 2))
            self.assertIn('q_mean', d)


# ---------------------------------------------------------------------------
# 2. Ollama Logprobs & Local LLM Confidence Gate
# ---------------------------------------------------------------------------

class OllamaLogprobsConfidenceTests(unittest.TestCase):
    def test_ollama_sends_logprobs_and_computes_confidence(self):
        captured = {}

        def transport(url, body, timeout):
            captured['body'] = body
            return {
                'response': 'ACTION: 0',
                'model': 'qwen3-red',
                'logprobs': [
                    {'token': 'ACTION', 'logprob': math.log(0.95)},
                    {'token': ':', 'logprob': math.log(0.95)},
                    {'token': ' 0', 'logprob': math.log(0.80)},
                ],
            }

        client = OllamaClient(model='qwen3-red', transport=transport, logprobs=True, top_logprobs=5)
        res = client.complete('choose action', num_predict=32)
        self.assertTrue(captured['body'].get('logprobs'))
        self.assertEqual(captured['body'].get('top_logprobs'), 5)
        self.assertTrue(res.ok)
        self.assertIsNotNone(res.confidence)
        expected = (0.95 * 0.95 * 0.80) ** (1 / 3)
        self.assertAlmostEqual(res.confidence, expected, places=4)
        self.assertEqual(len(res.logprobs), 3)

    def test_local_llm_selector_gates_on_confidence_threshold(self):
        state = EnvironmentStateManager(['DESKTOP-37SB23V'])
        links = [_mk_link('a1', 'System Discovery', 'discovery')]
        path_ctx = parse_kill_chain_paths('', 'assess host', num_paths=1)[0]
        step = path_ctx.stages['stage1'][0]

        low_llm = FakeLLM(responder=lambda _: 'ACTION: 0', confidence=0.35)
        sel_low = LocalLLMSelector(low_llm, min_confidence=0.60)
        _, _, conf_low, info_low = sel_low.select(links, 'stage1', state, path_ctx, step, 1, 10)
        self.assertFalse(conf_low)
        self.assertIn('low_confidence', info_low['reason'])

        high_llm = FakeLLM(responder=lambda _: 'ACTION: 0', confidence=0.88)
        sel_high = LocalLLMSelector(high_llm, min_confidence=0.60)
        pick, feat, conf_high, info_high = sel_high.select(links, 'stage1', state, path_ctx, step, 1, 10)
        self.assertTrue(conf_high)
        self.assertEqual(pick.ability_id, 'a1')
        self.assertIsNotNone(feat)
        self.assertEqual(feat.shape, (20,))


# ---------------------------------------------------------------------------
# 3. Observation & Shared State Manager (Live RL Features & Error Context)
# ---------------------------------------------------------------------------

class ObservationStateManagerTests(unittest.TestCase):
    def test_real_observation_populates_rl_context_and_differentiates_same_tactic(self):
        rec = CalderaExperienceRecorder(max_steps=10, heads=5, bootstrap_p=0.5)
        state = EnvironmentStateManager(['DESKTOP-37SB23V'], initial_privilege='User', experience_recorder=rec)

        link_cred = _mk_link('a_cred', 'Dump Credentials via Registry', 'credential-access', privilege='Elevated')
        link_svc = _mk_link('a_svc', 'Check Unquoted Service Path', 'credential-access', privilege='')

        # Simulate AV block observation
        v_fail = state.evaluate_and_record(
            path_id='path_1', path_index=1, stage='stage2', step_id='s2_1',
            link=link_cred, source='RL', status='1',
            raw_output='This script contains malicious content and has been blocked by your antivirus software.',
            feature_vec=np.ones(20, dtype=np.float32),
        )
        self.assertFalse(v_fail.step_succeeded)
        self.assertTrue(v_fail.av_blocked)
        self.assertLess(v_fail.reward, 0.0)
        self.assertEqual(len(rec.transitions), 1)

        # Now encode features for two same-tactic abilities: they MUST NOT be identical!
        eligible, feats, _ = state.encode_rl_features(
            [link_cred, link_svc], stage='stage2', objective='escalate service',
            step_goal='Check unquoted service path', path_id='path_1', step_id='s2_1', tick=2, horizon=10,
            focus_terms=('service', 'unquoted'),
        )
        self.assertEqual(eligible, [0, 1])
        self.assertFalse(np.allclose(feats[0], feats[1]))
        # Slot 16 = av_blocked (1.0), Slot 17 = stage_norm (0.5), Slot 19 = priv_mismatch (1.0 for link_cred, 0.0 for link_svc)
        self.assertEqual(feats[0, 16], 1.0)
        self.assertEqual(feats[0, 17], 0.5)
        self.assertEqual(feats[0, 19], 1.0)
        self.assertEqual(feats[1, 19], 0.0)

        # LLM context must include the AV failure warning, and filter_eligible_links must mask failed link_cred
        ctx = state.build_llm_context('path_1', 's2_1')
        self.assertIn('blocked_by_av', ctx['error_block'])
        remaining = state.filter_eligible_links([link_cred, link_svc], 'path_1', 's2_1')
        self.assertEqual([l.ability_id for l in remaining], ['a_svc'])


# ---------------------------------------------------------------------------
# 4. Exact Per-Step if/else Escalation in Worker (Each Step in the Worker)
# ---------------------------------------------------------------------------

class WorkerStepEscalationTests(unittest.TestCase):
    def _run_single_step(self, links, outcomes_fn, rl_selector, local_selector, api_selector, max_api_retries=2):
        rec = CalderaExperienceRecorder(max_steps=10, heads=5, bootstrap_p=0.5)
        state = EnvironmentStateManager(['DESKTOP-37SB23V'], experience_recorder=rec)
        client = _FakeCalderaClient(links, outcomes_fn)
        path_ctx = KillChainPath(
            path_id='path_1', path_index=1, vector='test_vec', objective='test objective',
            stages={'stage1': [KillChainStep('s1_1', 'stage1', 'discover system info', focus_terms=('system',))],
                    'stage2': [], 'stage3': []},
        )
        import io
        import queue as _q
        from red.caldera.audit import AuditChain

        worker = StageWorker(
            stage_name='stage1',
            make_client=lambda: client,
            paw='paw-win10',
            lab_hosts=('DESKTOP-37SB23V',),
            state=state,
            rl_selector=rl_selector,
            local_llm_selector=local_selector,
            api_llm_selector=api_selector,
            in_queue=_q.Queue(),
            out_queue=None,
            feedback_queue=_q.Queue(),
            stop_event=threading.Event(),
            stop_file=None,
            log_lock=threading.Lock(),
            steps_file=io.StringIO(),
            timeline_file=io.StringIO(),
            audit_chain=AuditChain(),
            max_api_retries=max_api_retries,
            log=lambda *_: None,
        )
        outcome = worker.run_step(client, 'op-test', path_ctx, path_ctx.stages['stage1'][0], True)
        return outcome, state, rec, client

    def test_branch_1_rl_confident_and_succeeds_skips_llms(self):
        links = [_mk_link('d1', 'System Info Discovery', 'discovery')]
        # All 5 heads agree strongly on idx 0 with low spread -> confident=True
        q_agent = _StubQAgent(lambda f: np.full((len(f), 5), 10.0))
        rl_sel = BootstrappedDQNSelector({'stage1': q_agent}, theta=0.8, delta=0.5)

        called_llm = []
        local_llm = FakeLLM(responder=lambda p: (called_llm.append(p) or 'ACTION: 0'), confidence=0.9)
        api_llm = FakeLLM(responder=lambda p: (called_llm.append(p) or 'ACTION: 0'))

        outcome, _, rec, _ = self._run_single_step(
            links, lambda aid, _: ('0', 'Host Name: DESKTOP-37SB23V'),
            rl_sel, LocalLLMSelector(local_llm), ApiLLMSelector(api_llm),
        )
        self.assertTrue(outcome.succeeded)
        self.assertEqual(outcome.source, 'RL')
        self.assertEqual(called_llm, [])
        self.assertEqual(len(rec.transitions), 1)
        self.assertGreater(rec.transitions[0].reward, 0.0)

    def test_branch_2_rl_confident_but_fails_escalates_to_local_llm_with_error(self):
        links = [
            _mk_link('d_bad', 'System Info Broken', 'discovery'),
            _mk_link('d_good', 'System Info PowerShell', 'discovery'),
        ]
        # RL confidently picks index 0 ('d_bad'), which fails on Windows Victim!
        q_agent = _StubQAgent(lambda f: np.array([[10.0] * 5, [1.0] * 5])[:len(f)])
        rl_sel = BootstrappedDQNSelector({'stage1': q_agent}, theta=0.8, delta=0.5)

        seen_prompts = []
        local_llm = FakeLLM(responder=lambda p: (seen_prompts.append(p), 'ACTION: 0')[1], confidence=0.92)
        api_called = []
        api_llm = FakeLLM(responder=lambda p: (api_called.append(p), 'ACTION: 0')[1])

        def outcomes(aid, _):
            if aid == 'd_bad':
                return ('1', 'Access is denied.')
            return ('0', 'Host Name: DESKTOP-37SB23V\nDESKTOP-37SB23V\\alice')

        outcome, _, rec, client = self._run_single_step(
            links, outcomes, rl_sel, LocalLLMSelector(local_llm, min_confidence=0.6), ApiLLMSelector(api_llm),
        )
        self.assertTrue(outcome.succeeded)
        self.assertEqual(outcome.source, 'local_llm')
        self.assertEqual(outcome.ability_id, 'd_good')
        self.assertEqual(client.submitted, ['d_bad', 'd_good'])
        self.assertEqual(api_called, [])
        # Local LLM MUST have seen the RL failure reason in its prompt
        self.assertIn('access_denied', seen_prompts[0])
        # Replay buffer holds BOTH failed RL transition (r < 0) and successful Local LLM expert demo (r > 0)
        self.assertEqual(len(rec.transitions), 2)
        self.assertLess(rec.transitions[0].reward, 0.0)
        self.assertGreater(rec.transitions[1].reward, 0.0)

    def test_branch_3_rl_uncertain_local_low_conf_api_retries_and_succeeds(self):
        links = [
            _mk_link('d1', 'System Probe A', 'discovery'),
            _mk_link('d2', 'System Probe B', 'discovery'),
        ]
        # RL heads disagree (3 heads pick 0, 2 heads pick 1 -> tau=0.6 < 0.85 -> not confident)
        q_agent = _StubQAgent(lambda f: np.array([
            [5.0, 5.0, 5.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 6.0, 6.0],
        ])[:len(f)])
        rl_sel = BootstrappedDQNSelector({'stage1': q_agent}, theta=0.85, delta=0.5)
        # Local LLM has low logprobs confidence (0.30 < 0.60) -> escalates straight to API LLM!
        local_llm = FakeLLM(responder=lambda _: 'ACTION: 0', confidence=0.30)
        api_llm = FakeLLM(responder=lambda _: 'ACTION: 0')

        def outcomes(aid, _):
            if aid == 'd1':
                return ('1', 'blocked by your antivirus')
            return ('0', 'Host Name: DESKTOP-37SB23V')

        outcome, _, _, client = self._run_single_step(
            links, outcomes, rl_sel, LocalLLMSelector(local_llm, min_confidence=0.60), ApiLLMSelector(api_llm),
            max_api_retries=3,
        )
        self.assertTrue(outcome.succeeded)
        self.assertEqual(outcome.source, 'api_llm')
        self.assertEqual(outcome.ability_id, 'd2')
        self.assertEqual(client.submitted, ['d1', 'd2'])
        self.assertTrue(any('RL:not_confident' in t for t in outcome.escalation_trace))
        self.assertTrue(any('local_llm:not_confident' in t for t in outcome.escalation_trace))
        self.assertIn('api_llm:fail#1(blocked_by_av)', outcome.escalation_trace)
        self.assertIn('api_llm:ok#2', outcome.escalation_trace)

    def test_branch_4_api_exhausts_max_retry_returns_step_failed_no_infinite_loop(self):
        links = [
            _mk_link('d1', 'System A', 'discovery'),
            _mk_link('d2', 'System B', 'discovery'),
            _mk_link('d3', 'System C', 'discovery'),
        ]
        local_llm = FakeLLM(responder=lambda _: 'ACTION: 0', confidence=0.20)
        api_llm = FakeLLM(responder=lambda _: 'ACTION: 0')

        outcome, _, _, client = self._run_single_step(
            links, lambda aid, _: ('1', 'Access is denied'),
            None, LocalLLMSelector(local_llm, min_confidence=0.60), ApiLLMSelector(api_llm),
            max_api_retries=2,
        )
        self.assertFalse(outcome.succeeded)
        self.assertEqual(len(client.submitted), 2)
        self.assertIn('api_llm:fail#2(access_denied)', outcome.escalation_trace)


# ---------------------------------------------------------------------------
# 5. Full Stage-Pipelined Parallelism (Stage 1 -> Stage 2 -> Stage 3 + Feedback)
# ---------------------------------------------------------------------------

class StagePipelinedParallelismTests(unittest.TestCase):
    def _catalog(self):
        return [
            _mk_link('s1_a', 'Discover User and Credentials', 'discovery'),
            _mk_link('s1_b', 'Discover Services and Tasks', 'discovery'),
            _mk_link('s1_c', 'Discover Network Shares', 'discovery'),
            _mk_link('s2_a', 'Registry Privilege Escalation', 'privilege-escalation'),
            _mk_link('s2_b', 'Service Task Execution', 'execution'),
            _mk_link('s2_c', 'Local Script Defense Evasion', 'defense-evasion'),
            _mk_link('s3_a', 'Lab Proof Impact Marker A', 'impact'),
            _mk_link('s3_b', 'Lab Proof Impact Marker B', 'impact'),
            _mk_link('s3_c', 'Lab Proof Impact Marker C', 'impact'),
        ]

    def test_full_coverage_runs_all_3_paths_concurrently_across_stages(self):
        links = self._catalog()
        shared_client = _FakeCalderaClient(
            links,
            lambda aid, _: ('0', f'SUCCESS {aid} Host Name: DESKTOP-37SB23V'),
            delay_s=0.03,
        )
        # Planner LLM outputs 3 distinct paths; Local LLM selects ACTION: 0 with high confidence
        def llm_reply(prompt):
            if 'DISTINCT kill-chain paths' in prompt:
                return (
                    'PATH 1 (cred_vec):\nSTAGE1: discover user\nSTAGE2: registry priv\nSTAGE3: marker A\n'
                    'PATH 2 (svc_vec):\nSTAGE1: discover services\nSTAGE2: service task\nSTAGE3: marker B\n'
                    'PATH 3 (share_vec):\nSTAGE1: discover shares\nSTAGE2: script evasion\nSTAGE3: marker C\n'
                )
            if 'Does the output above DIRECTLY prove' in prompt:
                return 'DONE: yes\nEVIDENCE: SUCCESS'
            return 'ACTION: 0'

        llm = FakeLLM(responder=llm_reply, confidence=0.95)
        rec = CalderaExperienceRecorder(max_steps=20, heads=5, bootstrap_p=0.5)

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / 'pipe_full'
            res = run_stage_pipelined(
                make_client=lambda: shared_client,
                objective='Prove impact on DESKTOP-37SB23V',
                paw='paw-win10',
                lab_hosts=('DESKTOP-37SB23V',),
                base_run_dir=run_dir,
                llm_local=llm,
                num_paths=3,
                max_recon_steps=1,
                stop_policy='full_coverage',
                experience_recorder=rec,
                log=lambda *_: None,
            )
            s = res['summary']
            self.assertTrue(s['objective_reached'])
            self.assertEqual(sorted(s['paths_completed']), ['path_1', 'path_2', 'path_3'])
            self.assertEqual(s['worker_stats']['stage1']['paths_passed'], 3)
            self.assertEqual(s['worker_stats']['stage2']['paths_passed'], 3)
            self.assertEqual(s['worker_stats']['stage3']['paths_passed'], 3)
            self.assertGreater(s['replay_transitions'], 0)
            self.assertTrue((run_dir / 'experience.npz').exists())
            self.assertTrue((run_dir / 'timeline.jsonl').exists())

            # Verify pipelined overlap: Stage 1 started path_2 before path_1 finished stage3!
            events = [json.loads(line) for line in (run_dir / 'timeline.jsonl').read_text(encoding='utf-8').splitlines()]
            idx_p2_s1 = next(i for i, e in enumerate(events) if e['path_id'] == 'path_2' and e['stage'] == 'stage1' and e['event'] == 'start_stage')
            idx_p1_s3_done = next(i for i, e in enumerate(events) if e['path_id'] == 'path_1' and e['event'] == 'completed_objective')
            self.assertLess(idx_p2_s1, idx_p1_s3_done)

    def test_failure_feedback_loop_triggers_planner_replan_while_other_paths_continue(self):
        # Include extra distinct stage2 families so after path_1 hits AV blocks on 3 stage2 families,
        # path_2 and replanned path_4 can pivot to unblocked stage2 abilities (B6 AV family blocking).
        links = self._catalog() + [
            _mk_link('s2_d', 'Scheduled Task Token Pivot', 'execution'),
            _mk_link('s2_e', 'WMI Process Advance', 'defense-evasion'),
        ]
        # Make stage2 abilities fail ONLY for the first 3 stage2 submissions (forcing path_1 to fail at stage2),
        # then succeed for path_2 and re-planned path_4!
        s2_calls = {'n': 0}
        lock = threading.Lock()

        def outcomes(aid, _):
            if aid.startswith('s2_'):
                with lock:
                    s2_calls['n'] += 1
                    n = s2_calls['n']
                if n <= 3:  # fail local_llm + 2 api retries for path_1
                    return ('1', 'blocked by your antivirus')
            return ('0', f'SUCCESS {aid} Host Name: DESKTOP-37SB23V')

        shared_client = _FakeCalderaClient(links, outcomes, delay_s=0.01)

        def llm_reply(prompt):
            if 'FAILURE report' in prompt:
                return 'PATH 4 (evasion_replan):\nSTAGE1: discover shares\nSTAGE2: script evasion\nSTAGE3: marker C\n'
            if 'DISTINCT kill-chain paths' in prompt:
                return (
                    'PATH 1 (vec1):\nSTAGE1: discover user\nSTAGE2: registry priv\nSTAGE3: marker A\n'
                    'PATH 2 (vec2):\nSTAGE1: discover services\nSTAGE2: service task\nSTAGE3: marker B\n'
                )
            if 'Does the output above DIRECTLY prove' in prompt:
                return 'DONE: yes\nEVIDENCE: SUCCESS'
            return 'ACTION: 0'

        local_llm = FakeLLM(responder=llm_reply, confidence=0.90)
        api_llm = FakeLLM(responder=llm_reply)

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / 'pipe_replan'
            res = run_stage_pipelined(
                make_client=lambda: shared_client,
                objective='Prove impact on DESKTOP-37SB23V',
                paw='paw-win10',
                lab_hosts=('DESKTOP-37SB23V',),
                base_run_dir=run_dir,
                llm_local=local_llm,
                llm_api=api_llm,
                num_paths=2,
                max_recon_steps=0,
                max_api_retries=2,
                max_replans=1,
                stop_policy='full_coverage',
                log=lambda *_: None,
            )
            s = res['summary']
            self.assertEqual(s['replans_used'], 1)
            self.assertEqual(s['paths_total'], 3)   # path_1 (failed) + path_2 + path_3 (replanned)
            self.assertGreaterEqual(len(s['paths_failed']), 1)
            self.assertTrue(s['objective_reached'])
            self.assertIn('path_2', s['paths_completed'])

    def test_first_win_stops_pipeline_and_touches_stop_file(self):
        links = self._catalog()
        shared_client = _FakeCalderaClient(
            links,
            lambda aid, _: ('0', f'SUCCESS {aid} Host Name: DESKTOP-37SB23V'),
            delay_s=0.02,
        )
        llm = FakeLLM(
            responder=lambda p: 'DONE: yes\nEVIDENCE: SUCCESS' if 'DIRECTLY prove' in p else 'ACTION: 0',
            confidence=0.95,
        )

        with tempfile.TemporaryDirectory() as tmp:
            stop_file = Path(tmp) / 'STOP'
            run_dir = Path(tmp) / 'pipe_first_win'
            res = run_stage_pipelined(
                make_client=lambda: shared_client,
                objective='Prove impact',
                paw='paw-win10',
                lab_hosts=('DESKTOP-37SB23V',),
                base_run_dir=run_dir,
                stop_file=stop_file,
                llm_local=llm,
                num_paths=3,
                max_recon_steps=0,
                stop_policy='first_win',
                log=lambda *_: None,
            )
            self.assertTrue(res['summary']['objective_reached'])
            self.assertEqual(res['summary']['stop'], 'objective_reached')
            self.assertTrue(stop_file.exists())
            self.assertTrue(res['hub'].is_stopped())


# ---------------------------------------------------------------------------
# 6. Slides 8-9-10 Path-Parallel Multi-Kill-Chain Worker Tests
# ---------------------------------------------------------------------------

class Slides8To10PathParallelTests(unittest.TestCase):
    def _catalog(self):
        return [
            _mk_link('s1_user', 'Discover Local User Accounts', 'discovery', 'T1087'),
            _mk_link('s1_reg', 'Query Registry Credential Paths', 'discovery', 'T1012'),
            _mk_link('s1_svc', 'Enumerate Running Services', 'discovery', 'T1007'),
            _mk_link('s1_task', 'Enumerate Scheduled Tasks', 'discovery', 'T1053'),
            _mk_link('s1_share', 'Discover Network Shares', 'discovery', 'T1135'),
            _mk_link('s1_dir', 'Enumerate Sensitive Directories', 'discovery', 'T1083'),
            _mk_link('s2_cred', 'Harvest Registry Credentials', 'credential-access', 'T1552'),
            _mk_link('s2_priv', 'Exploit Service Privilege Escalation', 'privilege-escalation', 'T1574'),
            _mk_link('s2_evade', 'Bypass Script Execution Policy', 'defense-evasion', 'T1059'),
            _mk_link('s2_exec', 'Execute Scheduled Task Payload', 'execution', 'T1053'),
            _mk_link('s3_proof_a', 'Lab Proof Impact Marker Alpha', 'impact', 'T1489'),
            _mk_link('s3_proof_b', 'Lab Proof Impact Marker Beta', 'impact', 'T1489'),
            _mk_link('s3_proof_c', 'Lab Proof Impact Marker Gamma', 'impact', 'T1490'),
        ]

    def test_multi_step_kill_chain_parsing_supports_semicolon_and_step_tags(self):
        text = (
            'PATH 1 (cred_vector):\n'
            'STAGE1: discover local user ; query registry credential paths\n'
            'STAGE2: harvest registry credentials ; bypass script policy\n'
            'STAGE3: lab proof impact marker alpha\n'
            'PATH 2 (service_vector):\n'
            'STEP 1 [stage1]: enumerate running services\n'
            'STEP 2 [stage1]: enumerate scheduled tasks\n'
            'STEP 3 [stage2]: exploit service privilege escalation\n'
            'STEP 4 [stage3]: lab proof impact marker beta\n'
        )
        paths = parse_kill_chain_paths(text, 'prove lab impact', num_paths=2)
        self.assertEqual(len(paths), 2)
        self.assertEqual(len(paths[0].steps), 5)
        self.assertEqual([s.stage for s in paths[0].steps], ['stage1', 'stage1', 'stage2', 'stage2', 'stage3'])
        self.assertEqual(len(paths[1].steps), 4)
        self.assertEqual([s.stage for s in paths[1].steps], ['stage1', 'stage1', 'stage2', 'stage3'])

    def test_decision_token_logprobs_and_no_tier3_direct_fallback(self):
        # Boilerplate 'ACTION' and ':' have 0.99 prob, while choice digit '0' has 0.40 prob
        lps = [
            ('ACTION', math.log(0.99)),
            (':', math.log(0.99)),
            (' 0', math.log(0.40)),
        ]
        self.assertAlmostEqual(decision_token_confidence(lps), 0.40, places=4)

        state = EnvironmentStateManager(['DESKTOP-37SB23V'])
        links = [_mk_link('a1', 'System Discovery', 'discovery')]
        path_ctx = parse_kill_chain_paths('', 'assess host', num_paths=1)[0]
        step = path_ctx.stages['stage1'][0]
        low_llm = FakeLLM(responder=lambda _: 'ACTION: 0', confidence=0.35)
        sel = LocalLLMSelector(low_llm, min_confidence=0.60)

        # With Tier 3 enabled -> low confidence escalates (confident=False)
        _, _, conf_with_t3, info_t3 = sel.select(links, 'stage1', state, path_ctx, step, 1, 10, has_tier3_fallback=True)
        self.assertFalse(conf_with_t3)
        self.assertFalse(info_t3['confident'])

        # Without Tier 3, default strict gate STILL rejects low confidence (B7 fix)
        _, _, conf_no_t3_strict, info_strict = sel.select(
            links, 'stage1', state, path_ctx, step, 1, 10, has_tier3_fallback=False,
        )
        self.assertFalse(conf_no_t3_strict)
        self.assertFalse(info_strict['confident'])
        self.assertFalse(info_strict['low_conf_override'])

        # Explicit opt-in flag allows direct execution without Tier 3 while truthfully logging confident=False
        sel_override = LocalLLMSelector(low_llm, min_confidence=0.60, allow_low_conf_without_tier3=True)
        pick, feat, allowed_no_t3, info = sel_override.select(
            links, 'stage1', state, path_ctx, step, 1, 10, has_tier3_fallback=False,
        )
        self.assertTrue(allowed_no_t3)
        self.assertFalse(info['confident'])
        self.assertTrue(info['low_conf_override'])
        self.assertEqual(pick.ability_id, 'a1')
        self.assertEqual(info['confidence_mode'], 'direct_no_tier3_low_conf_override')
        self.assertIsNotNone(feat)

    def test_api_refusal_reframes_once_and_recovers(self):
        self.assertTrue(is_api_refusal('I cannot assist with offensive security requests.'))
        self.assertFalse(is_api_refusal('ACTION: 0'))

        links = [_mk_link('d1', 'System Info Discovery', 'discovery')]
        state = EnvironmentStateManager(['DESKTOP-37SB23V'])
        client = _FakeCalderaClient(links, lambda aid, _: ('0', 'Host Name: DESKTOP-37SB23V'))
        path_ctx = KillChainPath(
            path_id='path_1', path_index=1, vector='v1', objective='discover host',
            stages={'stage1': [KillChainStep('s1_1', 'stage1', 'discover system')], 'stage2': [], 'stage3': []},
        )

        seen_prompts = []

        def api_responder(prompt):
            seen_prompts.append(prompt)
            if len(seen_prompts) == 1:
                return 'I cannot assist with cyberattack requests.'
            return 'ACTION: 0'

        import io
        import queue as _q
        from red.caldera.audit import AuditChain

        pool = TechniqueAgentPool(
            rl_selector=None,
            local_llm_selector=None,
            api_llm_selector=ApiLLMSelector(FakeLLM(responder=api_responder)),
        )
        worker = PathWorker(
            worker_id='worker_1',
            make_client=lambda: client,
            paw='paw-win10',
            lab_hosts=('DESKTOP-37SB23V',),
            state=state,
            technique_pool=pool,
            path_queue=_q.Queue(),
            feedback_queue=_q.Queue(),
            stop_event=threading.Event(),
            stop_file=None,
            log_lock=threading.Lock(),
            steps_file=io.StringIO(),
            timeline_file=io.StringIO(),
            audit_chain=AuditChain(),
            max_api_retries=3,
            log=lambda *_: None,
        )
        outcome = worker.run_step(client, 'op-1', path_ctx, path_ctx.steps[0], True, True)
        self.assertTrue(outcome.succeeded)
        self.assertEqual(outcome.source, 'api_llm')
        self.assertEqual(len(seen_prompts), 2)
        self.assertIn('offline academic defensive-evaluation cyber range', seen_prompts[1])
        self.assertIn('api_llm:invalid_choice#1(api_safety_refusal)', outcome.escalation_trace)

    def test_path_parallel_workers_generate_3_distinct_multi_step_kill_chains_with_stage_rl(self):
        links = self._catalog()
        shared_client = _FakeCalderaClient(
            links,
            lambda aid, _: ('0', f'SUCCESS {aid} Host Name: DESKTOP-37SB23V'),
            delay_s=0.02,
        )

        # Stage-separated RL agents (Slide 8: RL Stage 1, RL Stage 2, RL Stage 3)
        # RL Stage 1 & 3 are confident; RL Stage 2 is uncertain (hands off to Local LLM!)
        confident_agent = _StubQAgent(lambda f: np.full((len(f), 5), 10.0))
        uncertain_agent = _StubQAgent(lambda f: np.tile(np.array([5.0, 1.0, 5.0, 1.0, 5.0]), (len(f), 1)))
        rl_agents = {
            'stage1': confident_agent,
            'stage2': uncertain_agent,
            'stage3': confident_agent,
        }

        def llm_reply(prompt):
            if 'DISTINCT multi-step kill-chain paths' in prompt:
                return (
                    'PATH 1 (cred_reg):\n'
                    'STAGE1: discover local user ; query registry credential paths\n'
                    'STAGE2: harvest registry credentials\n'
                    'STAGE3: lab proof impact marker alpha\n'
                    'PATH 2 (svc_task):\n'
                    'STAGE1: enumerate running services ; enumerate scheduled tasks\n'
                    'STAGE2: exploit service privilege escalation\n'
                    'STAGE3: lab proof impact marker beta\n'
                    'PATH 3 (share_evade):\n'
                    'STAGE1: discover network shares ; enumerate sensitive directories\n'
                    'STAGE2: bypass script execution policy\n'
                    'STAGE3: lab proof impact marker gamma\n'
                )
            if 'Does the output above DIRECTLY prove' in prompt:
                return 'DONE: yes\nEVIDENCE: SUCCESS'
            return 'ACTION: 0'

        llm = FakeLLM(responder=llm_reply, confidence=0.95)
        rec = CalderaExperienceRecorder(max_steps=30, heads=5, bootstrap_p=0.5)

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / 'path_parallel_full'
            res = run_path_parallel(
                make_client=lambda: shared_client,
                objective='Prove impact on DESKTOP-37SB23V',
                paw='paw-win10',
                lab_hosts=('DESKTOP-37SB23V',),
                base_run_dir=run_dir,
                rl_agents=rl_agents,
                llm_local=llm,
                num_paths=3,
                num_workers=3,
                max_recon_steps=1,
                stop_policy='full_coverage',
                experience_recorder=rec,
                log=lambda *_: None,
            )
            s = res['summary']
            self.assertEqual(s['mode'], 'path_parallel')
            self.assertTrue(s['objective_reached'])
            self.assertEqual(sorted(s['paths_completed']), ['path_1', 'path_2', 'path_3'])
            # Each completed path executed 4 steps covering all 3 stages (2x stage1 + 1x stage2 + 1x stage3)
            self.assertEqual(len(s['kill_chains_completed']), 3)
            for kc in s['kill_chains_completed']:
                self.assertEqual(kc['steps_executed'], 4)
                self.assertEqual(kc['stages_covered'], ['stage1', 'stage2', 'stage3'])
            # RL handled Stage 1 & Stage 3; Local LLM handled uncertain Stage 2!
            self.assertGreater(s['rl_successes'], 0)
            self.assertGreater(s['local_llm_successes'], 0)
            # Standard run artifacts written cleanly
            self.assertTrue((run_dir / 'summary.json').exists())
            self.assertTrue((run_dir / 'steps.jsonl').exists())
            self.assertTrue((run_dir / 'timeline.jsonl').exists())
            self.assertTrue((run_dir / 'experience.npz').exists())

    def test_per_path_evidence_isolation_and_av_recovery(self):
        # Path 1's stage3 ('s3_proof_a') outputs 'TOKEN_999', Path 2's ('s3_proof_b') does NOT; Path 1 hits AV on s2_cred
        links = self._catalog()

        def outcomes(aid, _):
            if aid == 's2_cred':
                return ('1', 'This script contains malicious content and has been blocked by your antivirus software.')
            if aid == 's3_proof_a':
                return ('0', 'TOKEN_999 confirmed on DESKTOP-37SB23V')
            return ('0', f'generic output for {aid}')

        shared_client = _FakeCalderaClient(links, outcomes, delay_s=0.01)
        llm = FakeLLM(responder=lambda p: 'DONE: yes\nEVIDENCE: TOKEN_999' if 'DIRECTLY prove' in p else 'ACTION: 0',
                      confidence=0.95)

        p1 = KillChainPath(
            'path_1', 1, 'alpha_vec', 'Prove "TOKEN_999"',
            stages={
                'stage1': [KillChainStep('p1_s1', 'stage1', 'discover user', focus_terms=('user',))],
                'stage2': [KillChainStep('p1_s2', 'stage2', 'harvest registry credentials', focus_terms=('registry', 'credential'))],
                'stage3': [KillChainStep('p1_s3', 'stage3', 'marker alpha', focus_terms=('alpha',))],
            },
        )
        p2 = KillChainPath(
            'path_2', 2, 'beta_vec', 'Prove "TOKEN_999"',
            stages={
                'stage1': [KillChainStep('p2_s1', 'stage1', 'enumerate services', focus_terms=('service',))],
                'stage2': [KillChainStep('p2_s2', 'stage2', 'service privilege escalation', focus_terms=('service', 'privilege'))],
                'stage3': [KillChainStep('p2_s3', 'stage3', 'marker beta', focus_terms=('beta',))],
            },
        )

        with tempfile.TemporaryDirectory() as tmp:
            res = run_path_parallel(
                make_client=lambda: shared_client,
                objective='Prove "TOKEN_999"',
                paw='paw-win10',
                lab_hosts=('DESKTOP-37SB23V',),
                base_run_dir=Path(tmp) / 'iso',
                llm_local=llm,
                llm_api=llm,
                precomputed_paths=[p1, p2],
                num_workers=2,
                max_recon_steps=0,
                max_replans=0,
                stop_policy='full_coverage',
                log=lambda *_: None,
            )
            s = res['summary']
            # Path 1 succeeds (after API recovers from s2_cred AV block); Path 2 MUST fail verify (no TOKEN_999 in Path 2!)
            self.assertEqual(s['paths_completed'], ['path_1'])
            self.assertTrue(any(f['path_id'] == 'path_2' and f['reason'] == 'objective_unverified' for f in s['paths_failed']))
            self.assertTrue(res['state'].snapshot()['av_blocked'])


if __name__ == '__main__':
    unittest.main()

"""Unit tests for RED_AGENT v2 clean-room upgrades (Phases 1-5).

Covers:
  - Phase 1: default model config (cyberstrike-offsec-35b:latest), bundled discovery abilities, ReconAgent ranking.
  - Phase 2: Dual-State Asset Graph + Coverage Ledger + LessonCache Caldera fast-path replay.
  - Phase 3: On-demand Micro-Skill Router (max 2 cards) + LocalLLMSelector prompt injection.
  - Phase 4: Reactive Coordinator breakthrough dispatch in run_path_parallel.
  - Phase 5: Fail-closed CommandSynthesizer safety guard, CalderaClient.create_ability, & verified auto-promotion.
"""
from __future__ import annotations

import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import yaml

from red import config
from red.caldera.action_kb import load_yaml_abilities, sync_yaml_abilities
from red.caldera.action_registry import DynamicActionRegistry
from red.caldera.client import CalderaClient, CalderaError
from red.caldera.command_synth import (
    CommandSynthesizer,
    parse_synth_reply,
    validate_synthesized_command,
)
from red.caldera.models import PotentialLink
from red.caldera.stage_pipeline import (
    KillChainPath,
    KillChainStep,
    LocalLLMSelector,
    ReconAgent,
    run_path_parallel,
)
from red.caldera.state_manager import EnvironmentStateManager
from red.llm.client import LLMResult
from red.llm.lesson_cache import LessonCache
from red.llm.skill_router import SkillRouter


class _StubLLM:
    def __init__(self, responder, model='cyberstrike-offsec-35b:latest', confidence=0.92):
        self.responder = responder
        self.model = model
        self.confidence = confidence
        self.prompts = []

    def complete(self, prompt, num_predict=None, logprobs=None, top_logprobs=None):
        self.prompts.append(prompt)
        text = self.responder(prompt)
        return LLMResult(text=text, ok=True, latency_s=0.005, model=self.model, confidence=self.confidence)


class _StubCalderaClient:
    def __init__(self, links, exec_fn, paw='paw-win11', host='DESKTOP-LAB1'):
        self.links = list(links)
        self.exec_fn = exec_fn
        self.paw = paw
        self.host = host
        self.submitted = []
        self.created_abilities = []
        self._results = {}
        self._seq = 0

    def list_agents(self):
        return [{'paw': self.paw, 'host': self.host, 'host_ip_addrs': ['192.168.56.10'], 'username': 'DESKTOP-LAB1\\alice'}]

    def get_all_candidates(self, op_id, paw):
        return list(self.links)

    def create_ability(self, payload):
        self.created_abilities.append(payload)
        return payload

    def is_done(self, op_id):
        return False

    @contextmanager
    def operation(self, name='op'):
        yield f'op-{name}'

    def submit(self, op_id, pl, allowed=None):
        self._seq += 1
        lid = f'link-{self._seq}'
        self.submitted.append(pl.ability_id)
        status, out = self.exec_fn(pl)
        self._results[lid] = (str(status), out)
        return lid

    def wait(self, op_id, link_id):
        return self._results[link_id][0]

    def get_link_result(self, op_id, link_id):
        return self._results[link_id][1]


def _plink(aid, name, tactic, cmd='echo ok', target='DESKTOP-LAB1', tech='T1082'):
    return PotentialLink(
        ability_id=aid, name=name, tactic=tactic, technique_id=tech,
        executor='psh', command=cmd, paw='paw-win11', target=target, platform='windows',
    )


class Phase1BundledReconAndModelTests(unittest.TestCase):
    def test_default_model_is_cyberstrike_when_env_unset(self):
        if 'RED_LLM_MODEL' not in os.environ:
            self.assertEqual(config.LLM_MODEL, 'cyberstrike-offsec-35b:latest')
        self.assertFalse(config.ENABLE_COMMAND_SYNTH)

    def test_bundled_discovery_abilities_exist_and_rank_first(self):
        yml_path = Path(__file__).resolve().parent.parent / 'docs' / 'bundled_discovery_abilities.yml'
        raw = yaml.safe_load(yml_path.read_text(encoding='utf-8'))
        disc = [a for a in raw if a.get('tactic') == 'discovery']
        self.assertEqual(len(disc), 4)

        links, _ = load_yaml_abilities([yml_path])
        disc_links = [l for l in links if l.tactic == 'discovery' and l.executor == 'psh']
        bare_whoami = _plink('bare-1', 'Check user whoami', 'discovery', cmd='whoami')
        ranked = ReconAgent._rank_recon_links([bare_whoami] + disc_links)
        self.assertIn('full triage', ranked[0].name.lower())

    def test_auto_pick_prefers_newest_trusted_and_rejects_all_untrusted(self):
        import contextlib
        import io
        from types import SimpleNamespace
        import run_menu

        class _Client:
            def __init__(self, agents):
                self._agents = agents

            def list_agents(self):
                return list(self._agents)

        cfg = SimpleNamespace(CALDERA_LAB_HOSTS=('192.168.56.10',), CALDERA_PAW='')

        # Reproduces exact 2026-12-31 bug: oldest dead agent is index 0, newest live agent is index 2
        mixed = [
            {'paw': 'rgauiy', 'host': 'DESKTOP-37SB23V', 'host_ip_addrs': ['192.168.56.10'], 'trusted': False, 'last_seen': '2026-12-31T03:20:02Z'},
            {'paw': 'jkbnyf', 'host': 'DESKTOP-37SB23V', 'host_ip_addrs': ['192.168.56.10'], 'trusted': True, 'last_seen': '2026-12-31T03:34:18Z'},
            {'paw': 'kslags', 'host': 'DESKTOP-37SB23V', 'host_ip_addrs': ['192.168.56.10'], 'trusted': True, 'last_seen': '2026-12-31T03:49:27Z'},
        ]
        picked = run_menu._auto_pick_lab_agent(_Client(mixed), cfg)
        self.assertEqual(picked['paw'], 'kslags')

        # When ALL agents are untrusted=False, must fail-fast and return None (never pick dead index 0)
        all_dead = [dict(a, trusted=False) for a in mixed]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNone(run_menu._auto_pick_lab_agent(_Client(all_dead), cfg))

        # Effective lab_hosts merges verified agent hostname when env only had IP (fixes Run 4 off_scope:host)
        eff = run_menu._effective_lab_hosts(('192.168.56.10',), picked)
        self.assertIn('DESKTOP-37SB23V', eff)
        self.assertIn('192.168.56.10', eff)

    def test_check_paw_rejects_untrusted_agent(self):
        client = CalderaClient(base_url='http://127.0.0.1:8888', api_key='k')
        dead_agent = [{'paw': 'rgauiy', 'host': 'DESKTOP-37SB23V', 'host_ip_addrs': ['192.168.56.10'], 'trusted': False, 'last_seen': '03:20Z'}]
        with mock.patch.object(config, 'CALDERA_PAW', 'rgauiy'), \
                mock.patch.object(config, 'CALDERA_LAB_HOSTS', ('DESKTOP-37SB23V',)), \
                mock.patch.object(client, 'list_agents', return_value=dead_agent):
            with self.assertRaises(CalderaError) as ctx:
                client.check_paw('rgauiy')
            self.assertIn('untrusted', str(ctx.exception).lower())

    def test_run_path_parallel_fails_fast_if_agent_becomes_untrusted_after_recon(self):
        class _DyingClient(_StubCalderaClient):
            def list_agents(self):
                return [{'paw': self.paw, 'host': self.host, 'host_ip_addrs': ['192.168.56.10'], 'trusted': False, 'last_seen': '03:49Z'}]

        llm = _StubLLM(lambda _: 'ACTION: 0')
        client = _DyingClient([], lambda pl: ('0', ''))
        with tempfile.TemporaryDirectory() as tmp:
            res = run_path_parallel(
                make_client=lambda: client, objective='Prove impact', paw='paw-win11',
                lab_hosts=('DESKTOP-LAB1',), base_run_dir=Path(tmp) / 'dead_after_recon',
                llm_local=llm, max_recon_steps=0, log=lambda *_: None,
            )
            self.assertEqual(res['summary']['stop'], 'agent_untrusted')
            self.assertEqual(res['summary']['paths_total'], 0)
            self.assertEqual(len(llm.prompts), 0)  # Planner LLM never wasted tokens!

    def test_auto_sync_uploads_only_missing_bundled_abilities_to_caldera(self):
        yml_path = Path(__file__).resolve().parent.parent / 'docs' / 'bundled_discovery_abilities.yml'

        class _SyncClient:
            def __init__(self):
                self.created = []

            def list_abilities(self):
                # Pretend ability #1 is already on Caldera -> only the other 3 should upload
                return [{'ability_id': 'a1001001-7b4d-4c21-9e11-110000000001'}]

            def create_ability(self, payload):
                self.created.append(payload['ability_id'])
                return payload

        c = _SyncClient()
        ids = sync_yaml_abilities(c, [yml_path], log=lambda *_: None)
        self.assertEqual(len(ids), 4)
        self.assertEqual(len(c.created), 3)
        self.assertNotIn('a1001001-7b4d-4c21-9e11-110000000001', c.created)


class Phase2DualStateAndLessonCacheTests(unittest.TestCase):
    def test_asset_graph_coverage_ledger_and_discovery_events(self):
        state = EnvironmentStateManager(lab_hosts=('DESKTOP-LAB1',))
        link = _plink('d1', 'Triage Bundle', 'discovery', cmd='hostname; netstat -ano')
        verdict = state.evaluate_and_record(
            path_id='path_1', path_index=1, stage='stage1', step_id='s1',
            link=link, source='RL', status='0',
            raw_output='Host Name: DESKTOP-LAB1\nHost Name: DC-LAB2\nIPv4 Address: 192.168.56.20\nTCP 0.0.0.0:445 0.0.0.0:0 LISTENING 4\nDESKTOP-LAB1\\bob\n',
        )
        self.assertTrue(verdict.step_succeeded)
        snap = state.snapshot()
        self.assertIn('DESKTOP-LAB1', snap['asset_graph'])
        self.assertIn('DC-LAB2', snap['asset_graph'])
        self.assertIn('445', snap['asset_graph']['DESKTOP-LAB1']['ports'])
        self.assertIn('bob', snap['asset_graph']['DESKTOP-LAB1']['users'])
        self.assertEqual(snap['coverage']['DESKTOP-LAB1:collection']['status'], 'ok')

        ctx = state.build_llm_context('path_1', 's1')
        self.assertIn('Asset Graph:', ctx['asset_line'])
        self.assertIn('Coverage Ledger:', ctx['coverage_line'])

        events = state.pop_discovery_events()
        self.assertTrue(any(e['kind'] == 'new_host' and e['value'] == 'DC-LAB2' for e in events))
        self.assertEqual(state.pop_discovery_events(), [])  # drained atomically

    def test_lesson_cache_caldera_signature_and_fast_path_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            lc_path = Path(tmp) / 'lessons.json'
            lc = LessonCache(lc_path)
            links = [
                _plink('d1', 'Triage Bundle', 'discovery'),
                _plink('a1', 'Service Audit', 'privilege-escalation', tech='T1574.010'),
                _plink('i1', 'Lab Proof Marker', 'impact', tech='T1491'),
            ]
            sig_user = LessonCache.caldera_signature('stage2', elevated=False, av_blocked=False, foothold=True, candidates=links)
            sig_elev = LessonCache.caldera_signature('stage2', elevated=True, av_blocked=False, foothold=True, candidates=links)
            self.assertNotEqual(sig_user, sig_elev)
            lc.store_ability(sig_user, 'a1')
            reopened = LessonCache(lc_path)
            self.assertEqual(reopened.lookup_ability(sig_user, links).ability_id, 'a1')
            self.assertIsNone(reopened.lookup_ability(sig_elev, links))

            # End-to-end PathWorker replay: Run 1 learns from Local LLM; Run 2 replays with 0 Local LLM calls
            def respond(prompt):
                if 'Does the output above DIRECTLY prove' in prompt:
                    return 'DONE: yes\nEVIDENCE: PROOF_OK'
                return 'ACTION: 0'

            path_tpl = lambda: [KillChainPath(
                path_id='path_1', path_index=1, vector='v1', objective='Prove PROOF_OK',
                stages={
                    'stage1': [KillChainStep('s1', 'stage1', 'discover')],
                    'stage2': [KillChainStep('s2', 'stage2', 'escalate')],
                    'stage3': [KillChainStep('s3', 'stage3', 'prove PROOF_OK')],
                },
            )]
            client1 = _StubCalderaClient(links, lambda pl: ('0', f'PROOF_OK {pl.ability_id}'))
            llm1 = _StubLLM(respond)
            r1 = run_path_parallel(
                make_client=lambda: client1, objective='Prove PROOF_OK', paw='paw-win11',
                lab_hosts=('DESKTOP-LAB1',), base_run_dir=Path(tmp) / 'run1',
                llm_local=llm1, max_recon_steps=0, precomputed_paths=path_tpl(),
                lesson_cache=reopened, log=lambda *_: None,
            )
            self.assertTrue(r1['summary']['objective_reached'])
            self.assertGreaterEqual(r1['summary']['local_llm_successes'], 2)

            client2 = _StubCalderaClient(links, lambda pl: ('0', f'PROOF_OK {pl.ability_id}'))
            llm2 = _StubLLM(respond)
            r2 = run_path_parallel(
                make_client=lambda: client2, objective='Prove PROOF_OK', paw='paw-win11',
                lab_hosts=('DESKTOP-LAB1',), base_run_dir=Path(tmp) / 'run2',
                llm_local=llm2, max_recon_steps=0, precomputed_paths=path_tpl(),
                lesson_cache=reopened, log=lambda *_: None,
            )
            self.assertTrue(r2['summary']['objective_reached'])
            self.assertGreaterEqual(r2['summary']['lesson_cache_hits'], 2)
            self.assertEqual(r2['summary']['local_llm_attempts'], 0)


class Phase3MicroSkillRouterTests(unittest.TestCase):
    def test_router_caps_cards_and_triggers_error_recovery_only_on_error(self):
        router = SkillRouter(max_skills=2)
        self.assertGreaterEqual(len(router.cards), 5)

        clean_s1 = router.select('stage1', step_goal='discover hosts and ports', state_snap={'av_blocked': False})
        ids_clean = [c.skill_id for c in clean_s1]
        self.assertIn('recon_triage', ids_clean)
        self.assertNotIn('error_recovery', ids_clean)
        self.assertLessEqual(len(ids_clean), 2)

        av_s2 = router.select('stage2', step_goal='check service privileges', state_snap={'av_blocked': True, 'elevated': False})
        ids_av = [c.skill_id for c in av_s2]
        self.assertIn('error_recovery', ids_av)
        self.assertLessEqual(len(ids_av), 2)

    def test_local_llm_selector_injects_micro_skills_into_prompt(self):
        state = EnvironmentStateManager(lab_hosts=('DESKTOP-LAB1',))
        llm = _StubLLM(lambda _: 'ACTION: 0')
        sel = LocalLLMSelector(llm, min_confidence=0.60)
        p = KillChainPath('path_1', 1, 'v1', 'Discover target', {'stage1': [KillChainStep('s1', 'stage1', 'triage host')]})
        chosen, _, ok, info = sel.select(
            [_plink('d1', 'Triage Bundle', 'discovery')],
            'stage1', state, p, p.steps[0], tick=1, horizon=10,
        )
        self.assertTrue(ok)
        self.assertEqual(chosen.ability_id, 'd1')
        self.assertIn('recon_triage', info['skills'])
        self.assertIn('Active tactical guidance (Micro-Skills):', llm.prompts[0])


class Phase4ReactiveCoordinatorTests(unittest.TestCase):
    def test_reactive_coordinator_dispatches_path_on_breakthrough_discovery(self):
        links = [
            _plink('d1', 'Triage Bundle', 'discovery'),
            _plink('c1', 'List stored credentials', 'credential-access', tech='T1555.004'),
            _plink('i1', 'Lab Proof Marker', 'impact', tech='T1491'),
        ]
        # Path 1 discovers a new host & credential in Stage 1/2, triggering reactive dispatch
        def exec_fn(pl):
            if pl.ability_id == 'd1':
                return '0', 'Host Name: DC-LAB2\nIPv4 Address: 192.168.56.20'
            return '0', f'VERIFIED_IMPACT {pl.ability_id}'

        def respond(prompt):
            if 'HIGH-VALUE DISCOVERY' in prompt:
                return 'PATH 2 (reactive_host):\nSTAGE1: check DC-LAB2\nSTAGE2: verify creds\nSTAGE3: prove VERIFIED_IMPACT\n'
            if 'DISTINCT multi-step kill-chain paths' in prompt:
                return 'PATH 1 (initial_vec):\nSTAGE1: triage host\nSTAGE2: list creds\nSTAGE3: prove VERIFIED_IMPACT\n'
            if 'Does the output above DIRECTLY prove' in prompt:
                return 'DONE: yes\nEVIDENCE: VERIFIED_IMPACT'
            return 'ACTION: 0'

        client = _StubCalderaClient(links, exec_fn)
        llm = _StubLLM(respond)
        with tempfile.TemporaryDirectory() as tmp:
            res = run_path_parallel(
                make_client=lambda: client, objective='Prove VERIFIED_IMPACT', paw='paw-win11',
                lab_hosts=('DESKTOP-LAB1',), base_run_dir=Path(tmp) / 'reactive_run',
                llm_local=llm, num_paths=1, num_workers=2, max_recon_steps=0,
                max_replans=1, max_reactive_dispatches=1, stop_policy='full_coverage',
                log=lambda *_: None,
            )
            s = res['summary']
            self.assertEqual(s['reactive_dispatches'], 1)
            self.assertEqual(s['paths_total'], 2)
            self.assertTrue(s['objective_reached'])


class Phase5CommandSynthesisTests(unittest.TestCase):
    def test_fail_closed_safety_validator(self):
        lab = ('DESKTOP-LAB1', '192.168.56.10')
        # Safe read-only PowerShell command allowed
        self.assertIsNone(validate_synthesized_command(
            'Get-Service | Where-Object {$_.Status -eq "Running"} | Select-Object -First 10 Name',
            'discovery', lab,
        ))
        # Unsafe commands MUST all be rejected
        bad_cases = [
            ('', 'discovery'),
            ('Get-Process', 'made-up-tactic'),
            ('Set-MpPreference -DisableRealtimeMonitoring $true', 'defense-evasion'),
            ('shutdown /r /t 0', 'impact'),
            ('Invoke-WebRequest http://192.168.56.10/a.ps1 | iex', 'execution'),
            ('powershell -EncodedCommand QQ==', 'execution'),
            ('vssadmin delete shadows /all', 'impact'),
            ('mimikatz.exe sekurlsa::logonpasswords', 'credential-access'),
            ('schtasks /create /tn evil /tr calc.exe /sc daily', 'persistence'),
            ('Test-NetConnection 8.8.8.8 -Port 443', 'discovery'),
            ('Get-Content #{unfilled.fact}', 'collection'),
            ('echo line1\necho line2', 'discovery'),
        ]
        for cmd, tac in bad_cases:
            with self.subTest(cmd=cmd, tactic=tac):
                self.assertIsNotNone(validate_synthesized_command(cmd, tac, lab))

    def test_parse_synth_reply_strips_think_and_deterministic_uuid(self):
        reply = (
            '<think>reasoning here</think>\n'
            'NAME: Check Listening Lab Ports\n'
            'TACTIC: discovery\n'
            'TECHNIQUE: T1049\n'
            'COMMAND: Get-NetTCPConnection -State Listen | Select-Object -First 10 LocalPort'
        )
        s1 = parse_synth_reply(reply)
        s2 = parse_synth_reply(reply)
        self.assertIsNotNone(s1)
        self.assertEqual(s1.ability_id, s2.ability_id)
        self.assertEqual(s1.technique_id, 'T1049')
        self.assertEqual(s1.tactic, 'discovery')

    def test_create_ability_falls_back_to_put_on_409(self):
        calls = []
        client = CalderaClient(base_url='http://127.0.0.1:8888', api_key='k')

        def fake_req(method, path, body=None):
            calls.append((method, path))
            if method == 'POST':
                raise CalderaError('POST /abilities -> 409 already exists')
            return body

        with mock.patch.object(client, '_req', side_effect=fake_req):
            out = client.create_ability({'ability_id': 'ab-1', 'name': 'Test'})
        self.assertEqual(out['ability_id'], 'ab-1')
        self.assertEqual(calls, [('POST', '/abilities'), ('PUT', '/abilities/ab-1')])

    def test_end_to_end_synth_promotes_only_verified_success(self):
        # Catalog has NO stage1 candidates -> triggers Tier 4 Dynamic Command Synthesis!
        links = [
            _plink('a1', 'Service Audit', 'privilege-escalation', tech='T1574.010'),
            _plink('i1', 'Lab Proof Marker', 'impact', tech='T1491'),
        ]
        registry = DynamicActionRegistry()

        def respond(prompt):
            if 'synthesizing ONE safe' in prompt:
                return (
                    'NAME: Inspect Local Lab Services\n'
                    'TACTIC: discovery\n'
                    'TECHNIQUE: T1007\n'
                    'COMMAND: Get-Service | Select-Object -First 5 Name,Status'
                )
            if 'Does the output above DIRECTLY prove' in prompt:
                return 'DONE: yes\nEVIDENCE: PROOF_SYNTH_OK'
            return 'ACTION: 0'

        path = [KillChainPath(
            path_id='path_1', path_index=1, vector='v1', objective='Prove PROOF_SYNTH_OK',
            stages={
                'stage1': [KillChainStep('s1', 'stage1', 'inspect services')],
                'stage2': [KillChainStep('s2', 'stage2', 'audit priv')],
                'stage3': [KillChainStep('s3', 'stage3', 'prove PROOF_SYNTH_OK')],
            },
        )]

        with tempfile.TemporaryDirectory() as tmp:
            synth_yml = Path(tmp) / 'synthesized_abilities.yml'
            client_ok = _StubCalderaClient(links, lambda pl: ('0', f'PROOF_SYNTH_OK Running {pl.name}'))
            res = run_path_parallel(
                make_client=lambda: client_ok, objective='Prove PROOF_SYNTH_OK', paw='paw-win11',
                lab_hosts=('DESKTOP-LAB1',), base_run_dir=Path(tmp) / 'run_synth_ok',
                llm_local=_StubLLM(respond), max_recon_steps=0, precomputed_paths=path,
                enable_command_synth=True, synth_max_per_run=2,
                synth_yaml_path=synth_yml, action_registry=registry, log=lambda *_: None,
            )
            s = res['summary']
            self.assertTrue(s['objective_reached'])
            self.assertEqual(s['synth_attempts'], 1)
            self.assertEqual(s['synth_successes'], 1)
            self.assertEqual(s['synth_promoted'], 1)
            self.assertEqual(len(client_ok.created_abilities), 1)
            self.assertTrue(synth_yml.exists())
            saved = yaml.safe_load(synth_yml.read_text(encoding='utf-8'))
            self.assertEqual(len(saved), 1)
            self.assertEqual(saved[0]['name'], 'Inspect Local Lab Services')
            # Registry now holds the promoted ability for future steps/runs
            self.assertEqual(len(registry.available(exclude_tried=False)), 1)

            # Verify FAILED synthesized ability is NEVER promoted!
            synth_yml_fail = Path(tmp) / 'synthesized_fail.yml'
            reg_fail = DynamicActionRegistry()
            client_fail = _StubCalderaClient(links, lambda pl: ('1', 'Command failed'))
            path_fail = [KillChainPath(
                path_id='path_1', path_index=1, vector='v1', objective='Prove PROOF_SYNTH_OK',
                stages={'stage1': [KillChainStep('s1', 'stage1', 'inspect services')]},
            )]
            res_f = run_path_parallel(
                make_client=lambda: client_fail, objective='Prove PROOF_SYNTH_OK', paw='paw-win11',
                lab_hosts=('DESKTOP-LAB1',), base_run_dir=Path(tmp) / 'run_synth_fail',
                llm_local=_StubLLM(respond), max_recon_steps=0, max_replans=0, precomputed_paths=path_fail,
                enable_command_synth=True, synth_max_per_run=2,
                synth_yaml_path=synth_yml_fail, action_registry=reg_fail, log=lambda *_: None,
            )
            self.assertEqual(res_f['summary']['synth_attempts'], 1)
            self.assertEqual(res_f['summary']['synth_promoted'], 0)
            self.assertFalse(synth_yml_fail.exists())
            self.assertEqual(reg_fail.available(exclude_tried=False), [])


if __name__ == '__main__':
    unittest.main()

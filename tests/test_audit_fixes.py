"""Offline unit tests for the audit fixes:
  1. Lab-host guardrail in run_menu (never overwrite CALDERA_LAB_HOSTS from server)
  2. OllamaClient configurable num_ctx (default 16384, not 1048576)
  3. HexStrike structured NTLM extraction (no standalone 32-hex false positives), bounded pool, NetExec share regex
  4. Multi-agent SharedMemoryHub stop signal sync & llm=None guard
  5. Experience pool merge with allow_pickle=False and updated meta count
"""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from red.caldera.experience import CalderaExperienceRecorder, merge_into_experience_pool
from red.caldera.multi_agent import run_multi_agentic
from red.hexstrike.cracker import NetExecVerifier
from red.hexstrike.integration import HexStrikeIntegration, extract_ntlm_hashes
from red.llm.ollama import OllamaClient


class OllamaNumCtxTests(unittest.TestCase):
    def test_default_num_ctx_is_16384_and_overridable(self):
        seen = []

        def tr(url, body, timeout):
            seen.append(body)
            return {'response': 'ACTION: 0'}

        OllamaClient(model='qwen3-red', transport=tr).complete('hi')
        self.assertEqual(seen[-1]['options']['num_ctx'], 16384)

        OllamaClient(model='qwen3-red', num_ctx=8192, transport=tr).complete('hi')
        self.assertEqual(seen[-1]['options']['num_ctx'], 8192)


class HexStrikeTests(unittest.TestCase):
    def test_extracts_secretsdump_and_sekurlsa_only(self):
        sample = (
            'GUID=a1b2c3d4e5f60718293a4b5c6d7e8f90\n'
            'MD5: 11223344556677889900aabbccddeeff\n'
            'Administrator:500:aad3b435b51404eeaad3b435b51404ee:8846f7eaee8fb117ad06bdd830b7586c:::\n'
            'Guest:501:aad3b435b51404eeaad3b435b51404ee:31d6cfe0d16ae931b73c59d7e0c089c0:::\n'
            '  * Username : alice\n'
            '  * NTLM     : 0cb6948805f797bf2a82807973b89537\n'
        )
        entries = extract_ntlm_hashes(sample)
        by_user = {e['user']: e['nt_hash'] for e in entries}
        self.assertEqual(by_user, {
            'Administrator': '8846f7eaee8fb117ad06bdd830b7586c',
            'alice': '0cb6948805f797bf2a82807973b89537',
        })

    def test_bounded_executor_pool(self):
        hs = HexStrikeIntegration(hub=None, lab_hosts=('lab-vm',), max_workers=2)
        try:
            self.assertEqual(hs._pool._max_workers, 2)
        finally:
            hs.shutdown(wait=False)

    def test_netexec_enum_shares_captures_share_name_before_permission(self):
        fake_stdout = (
            'SMB  192.168.56.10  445  WIN10  Share           Permissions     Remark\n'
            'SMB  192.168.56.10  445  WIN10  -----           -----------     ------\n'
            'SMB  192.168.56.10  445  WIN10  ADMIN$          READ,WRITE      Remote Admin\n'
            'SMB  192.168.56.10  445  WIN10  C$              READ            Default share\n'
            'SMB  192.168.56.10  445  WIN10  ShareData       WRITE           Drop folder\n'
        )
        fake_proc = SimpleNamespace(stdout=fake_stdout, stderr='')
        with mock.patch('red.hexstrike.cracker.subprocess.run', return_value=fake_proc):
            shares = NetExecVerifier.enum_shares('192.168.56.10', 'admin', password='pw')
        self.assertEqual(shares, ['ADMIN$', 'C$', 'ShareData'])


class MultiAgentHubSyncTests(unittest.TestCase):
    def test_winner_sets_hub_stop_signal(self):
        def fake(client, llm, objective, paw, lab_hosts, run_dir, stop_file, max_steps, **kw):
            Path(run_dir).mkdir(parents=True, exist_ok=True)
            return {'objective_reached': objective == 'win'}

        with tempfile.TemporaryDirectory() as tmp:
            res = run_multi_agentic(
                lambda: None, None, [('lose', 'p1'), ('win', 'p2')], ('h1',),
                Path(tmp) / 'run', Path(tmp) / 'STOP', max_steps=3, run_one=fake,
            )
        self.assertEqual(res['winner'], 1)
        self.assertTrue(res['hub'].is_stopped())
        self.assertEqual(res['hub'].status()['winner'], 1)


class ExperienceMergeTests(unittest.TestCase):
    def test_merge_updates_meta_and_loads_without_pickle(self):
        link = SimpleNamespace(tactic='discovery')
        with tempfile.TemporaryDirectory() as tmp:
            p1, p2, pool = Path(tmp) / 'e1.npz', Path(tmp) / 'e2.npz', Path(tmp) / 'merged.npz'
            for path in (p1, p2):
                rec = CalderaExperienceRecorder(max_steps=5, heads=5)
                rec.record_batch([link], tick=1)
                rec.close_batch([('0', 1)], next_links=[], next_tick=2)
                rec.save(path)
            merge_into_experience_pool(pool, [p1, p2], log=lambda _: None)
            with np.load(pool, allow_pickle=False) as data:
                meta = json.loads(str(data['meta']))
                self.assertEqual(meta['n'], 2)
                self.assertEqual(data['feature'].shape[0], 2)
            loaded = CalderaExperienceRecorder.load(pool)
            self.assertEqual(len(loaded), 2)


class LabHostGuardrailTests(unittest.TestCase):
    def test_sessions_refuse_empty_lab_hosts_without_overwriting(self):
        import run_menu
        fake_cfg = SimpleNamespace(CALDERA_LAB_HOSTS=(), CALDERA_PAW='', CALDERA_RUN_MAX_STEPS=5)
        agent = {'paw': 'p1', 'host': 'evil-prod-host'}
        with self.assertRaises(ValueError):
            run_menu.run_single_session(mock.Mock(), fake_cfg, agent, 'obj', log=lambda _: None)
        self.assertEqual(fake_cfg.CALDERA_LAB_HOSTS, ())

        with self.assertRaises(ValueError):
            run_menu.run_parallel_session(mock.Mock(), fake_cfg, [agent] * 3, 'obj', None, None, log=lambda _: None)
        self.assertEqual(fake_cfg.CALDERA_LAB_HOSTS, ())


if __name__ == '__main__':
    unittest.main()

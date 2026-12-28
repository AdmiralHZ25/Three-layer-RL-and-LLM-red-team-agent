"""Integration tests for the CybORG CAGE-4 Multi-Worker simulation adapter."""
import tempfile
import unittest
from pathlib import Path

from red.llm.client import LLMResult
from red.simulator.cage4_adapter import Cage4World
from red.simulator.cage4_sim import run_cage4_multiworker
from red.web.studio import discover_runs, load_run_detail


class _FastCage4StubLLM:
    model = 'cage4-test-stub'

    def complete(self, prompt: str, max_tokens: int = 256, **kwargs):
        low = prompt.lower()
        if 'paths' in low and 'path 1' in low or 'generate' in low and 'kill-chain' in low:
            text = (
                'PATH 1 | vector=subnet_discovery_pivot\n'
                'STAGE1: Step 1 DiscoverRemoteSystems subnet scan [T1018]; Step 2 StealthServiceDiscovery host scan [T1046]\n'
                'STAGE2: Step 3 ExploitRemoteService target host [T1210]; Step 4 PrivilegeEscalate on target [T1068]\n'
                'STAGE3: Step 5 Impact operational host [T1490]\n'
                'PATH 2 | vector=service_enum_pivot\n'
                'STAGE1: Step 1 StealthServiceDiscovery initial subnet [T1046]\n'
                'STAGE2: Step 2 AggressiveServiceDiscovery [T1046]; Step 3 ExploitRemoteService [T1210]\n'
                'STAGE3: Step 4 DegradeServices operational host [T1489]\n'
            )
            return LLMResult(text=text, model=self.model, latency_s=0.005, ok=True, confidence=0.92)
        if 'done:' in low or 'objective' in low and 'evidence' in low and 'verify' in low:
            if 'operational_impact_confirmed' in low:
                return LLMResult(text='DONE: yes\nEVIDENCE: OPERATIONAL_IMPACT_CONFIRMED', model=self.model, latency_s=0.002, ok=True, confidence=0.95)
            return LLMResult(text='DONE: no\nEVIDENCE: none', model=self.model, latency_s=0.002, ok=True, confidence=0.95)
        return LLMResult(text='ACTION: 0\nREASON: pick top legal CAGE-4 candidate', model=self.model, latency_s=0.003, ok=True, confidence=0.90)


class Cage4AdapterTests(unittest.TestCase):
    def test_world_emits_native_20d_features_and_executes_real_steps(self):
        world = Cage4World(seed=30000, horizon=30, blue=True)
        client = world.make_client()
        with client.operation('smoke') as op_id:
            links = client.get_all_candidates(op_id, 'cage4-seed-30000')
            self.assertGreater(len(links), 0)
            first = links[0]
            self.assertTrue(hasattr(first, '_sim_feature'))
            self.assertEqual(first._sim_feature.shape, (20,))
            link_id = client.submit(op_id, first)
            status = client.wait(op_id, link_id)
            self.assertIn(status, ('0', '1'))
            result_text = client.get_link_result(op_id, link_id)
            self.assertIn('CAGE-4 Tick', result_text)
            self.assertGreater(world.ticks, 0)

    def test_multiworker_harness_runs_on_real_cage4_and_loads_in_studio(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / 'cage4_sim' / 'seed30000_test'
            res = run_cage4_multiworker(
                seed=30000,
                out_dir=run_dir,
                llm_local=_FastCage4StubLLM(),
                use_rl=True,
                horizon=40,
                num_paths=2,
                num_workers=2,
                max_recon_steps=2,
                max_steps_budget=12,
                max_replans=1,
                log=lambda _: None,
            )
            c4 = res['cage4']
            self.assertGreater(c4['ticks'], 0)
            self.assertGreater(c4['decisions'], 0)
            self.assertTrue((run_dir / 'summary.json').exists())
            self.assertTrue((run_dir / 'harness_report.json').exists())
            self.assertTrue((run_dir / 'action_space_kb.json').exists())
            self.assertTrue((run_dir / 'cage4_metrics.json').exists())

            # Studio backend must discover & parse this real CAGE-4 run seamlessly
            runs = discover_runs(Path(tmp))
            self.assertEqual(len(runs), 1)
            detail = load_run_detail(Path(tmp), runs[0]['run_id'])
            self.assertIsNotNone(detail)
            self.assertGreater(len(detail['spans']), 2)
            self.assertTrue(detail['meta']['audit_valid'])


if __name__ == '__main__':
    unittest.main()

"""Integration tests for RED_AGENT Thesis Studio Web UI (red/web/studio.py)."""
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from red.caldera.harness import AgentHarness, AgentSolver, EvalScenario
from red.web.studio import create_studio_server, discover_runs, load_run_detail
from tests.test_architecture_comparison import (
    _TimedCalderaSim,
    _TimedLLM,
    _make_standard_responder,
    _win11_catalog,
)


class StudioUITests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.runs_root = Path(self._tmp.name)

        catalog = _win11_catalog()

        def outcomes(aid, _):
            if aid.startswith('s3_'):
                return ('0', f'IMPACT_PROVEN via {aid} on DESKTOP-WIN11')
            return ('0', f'OK {aid} DESKTOP-WIN11\\analyst')

        # Generate one real AgentHarness run (with ActionSpaceKB, audit chain, harness_report, purple export)
        scenario = EvalScenario(
            scenario_id='studio-smoke',
            name='Studio Smoke Run',
            objective='Complete end-to-end assessment and prove IMPACT_PROVEN on DESKTOP-WIN11',
            paw='win-studio-01',
            lab_hosts=('DESKTOP-WIN11',),
            cti_clues=('T1033 Discovery', 'T1053 Privilege Escalation', 'T1489 Lab Impact'),
            num_paths=3,
            num_workers=3,
            max_recon_steps=1,
            max_steps_budget=12,
            max_replans=2,
            stop_policy='full_coverage',
        )
        solver = AgentSolver(
            name='studio_full_llm',
            kind='path_parallel',
            llm_local=_TimedLLM('qwen3-red', _make_standard_responder(), delay_s=0.0),
        )
        self.run_dir = self.runs_root / 'caldera' / 'studio_smoke_run'
        AgentHarness().run(
            scenario=scenario,
            solver=solver,
            make_client=lambda: _TimedCalderaSim(catalog, outcomes),
            run_dir=self.run_dir,
            log=lambda _: None,
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_discover_and_load_real_harness_run(self):
        runs = discover_runs(self.runs_root)
        self.assertEqual(len(runs), 1)
        meta = runs[0]
        self.assertEqual(meta['name'], 'studio_smoke_run')
        self.assertTrue(meta['objective_reached'])
        self.assertEqual(meta['kill_chains_completed'], 3)
        self.assertTrue(meta['audit_valid'])
        self.assertTrue(meta['has_kb'])

        detail = load_run_detail(self.runs_root, meta['run_id'])
        self.assertIsNotNone(detail)
        orch = detail['orchestration']
        self.assertEqual(orch['planner']['paths_total'], 3)
        self.assertEqual(orch['planner']['paths_completed'], 3)
        self.assertGreater(orch['planner']['kb_eligible'], 0)
        self.assertEqual(len(orch['workers']), 3)
        self.assertTrue(detail['has_purple_export'])

        # Trace spans must contain root, ActionSpaceKB, and step executions
        span_ids = [s['id'] for s in detail['spans']]
        self.assertIn('root', span_ids)
        self.assertIn('kb', span_ids)
        self.assertTrue(any(sid.startswith('step_') for sid in span_ids))

        # v2 Dual-Graph & Findings/Evidence views populated
        dg = detail['dual_graph']
        self.assertGreaterEqual(len(dg['assets']), 1)
        self.assertEqual(len(dg['coverage']), 8)
        self.assertTrue(any(c['status'] == 'ok' for c in dg['coverage']))

        fv = detail['findings_view']
        self.assertEqual(len(fv['findings']), 3)
        self.assertTrue(fv['audit']['valid'])
        self.assertTrue(any(x['skill'] for x in fv['skills_used']))

    def test_path_traversal_rejected(self):
        for bad in ('', '../caldera', '..\\caldera', '/etc/passwd', 'caldera__..__..__etc'):
            self.assertIsNone(load_run_detail(self.runs_root, bad), f'must reject {bad!r}')

    def test_live_http_endpoints_and_stop_switch(self):
        server = create_studio_server(self.runs_root, host='127.0.0.1', port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f'http://127.0.0.1:{port}'
        try:
            # 1. HTML UI page
            with urllib.request.urlopen(base + '/', timeout=5) as r:
                self.assertEqual(r.status, 200)
                html = r.read().decode('utf-8')
                self.assertIn('RED_AGENT', html)
                self.assertIn('Orchestration', html)
                self.assertIn('Dual-Graph', html)
                self.assertIn('Trace', html)
                self.assertIn('Evidence &amp; Findings', html)
                self.assertNotIn('foxconn', html.lower())

            # 2. Health endpoint
            with urllib.request.urlopen(base + '/api/health', timeout=5) as r:
                health = json.loads(r.read().decode('utf-8'))
                self.assertTrue(health['ok'])

            # 3. Runs list
            with urllib.request.urlopen(base + '/api/runs', timeout=5) as r:
                runs_payload = json.loads(r.read().decode('utf-8'))
                self.assertEqual(len(runs_payload['runs']), 1)
                run_id = runs_payload['runs'][0]['run_id']

            # 4. Run detail
            with urllib.request.urlopen(base + '/api/runs/' + run_id, timeout=5) as r:
                detail = json.loads(r.read().decode('utf-8'))
                self.assertEqual(detail['run_id'], run_id)
                self.assertGreaterEqual(len(detail['spans']), 3)

            # 5. Comparisons endpoint
            with urllib.request.urlopen(base + '/api/comparisons', timeout=5) as r:
                comp = json.loads(r.read().decode('utf-8'))
                self.assertIn('harness_comparison', comp)
                self.assertIn('architecture_comparison', comp)

            # 6. Unknown run -> 404
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(base + '/api/runs/does_not_exist', timeout=5)
            self.assertEqual(ctx.exception.code, 404)

            # 7. Emergency STOP switch
            req = urllib.request.Request(base + '/api/stop', method='POST')
            with urllib.request.urlopen(req, timeout=5) as r:
                stop_payload = json.loads(r.read().decode('utf-8'))
                self.assertTrue(stop_payload['stopped'])
                self.assertTrue((self.runs_root / 'caldera' / 'STOP').exists())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)


if __name__ == '__main__':
    unittest.main()

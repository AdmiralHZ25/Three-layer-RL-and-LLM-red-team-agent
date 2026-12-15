"""Offline tests for the multi-agent coordinator (run_multi_agentic). No torch, no network, no Caldera:
a fake path-agent (run_one) stands in for run_agentic, so these test the coordinator logic only --
concurrent dispatch, winner detection, the shared stop_file, and failure isolation.

Run from the RED_AGENT folder:  python -B -m unittest tests.test_multi_agent -v
"""
import tempfile
import unittest
from pathlib import Path

from red.caldera.multi_agent import run_multi_agentic
from red.llm import FakeLLM


class MultiAgentTests(unittest.TestCase):
    def test_winner_touches_stop_file_and_all_paths_run(self):
        seen = []

        def fake(client, llm, objective, paw, lab_hosts, run_dir, stop_file, max_steps, **kw):
            seen.append(objective)
            Path(run_dir).mkdir(parents=True, exist_ok=True)
            return {'objective': objective, 'objective_reached': objective == 'win'}

        with tempfile.TemporaryDirectory() as tmp:
            stop = Path(tmp) / 'STOP'
            res = run_multi_agentic(lambda: object(), object(), [('lose', 'p1'), ('win', 'p2')],
                                    ('h1',), Path(tmp) / 'run', stop, max_steps=3, run_one=fake)
            self.assertEqual(sorted(seen), ['lose', 'win'])   # both paths ran
            self.assertEqual(res['winner'], 1)                # index of the 'win' task
            self.assertTrue(stop.exists())                    # winner touched the shared stop_file
            self.assertEqual(len(res['summaries']), 2)

    def test_no_winner_leaves_stop_file_untouched(self):
        def fake(client, llm, objective, paw, lab_hosts, run_dir, stop_file, max_steps, **kw):
            Path(run_dir).mkdir(parents=True, exist_ok=True)
            return {'objective_reached': False}

        with tempfile.TemporaryDirectory() as tmp:
            stop = Path(tmp) / 'STOP'
            res = run_multi_agentic(lambda: None, None, [('a', 'p1'), ('b', 'p2')], ('h1',),
                                    Path(tmp) / 'run', stop, max_steps=3, run_one=fake)
            self.assertIsNone(res['winner'])
            self.assertFalse(stop.exists())

    def test_a_failing_path_does_not_abort_the_winner(self):
        def fake(client, llm, objective, paw, lab_hosts, run_dir, stop_file, max_steps, **kw):
            Path(run_dir).mkdir(parents=True, exist_ok=True)
            if objective == 'boom':
                raise RuntimeError('lab down')
            return {'objective_reached': objective == 'win'}

        with tempfile.TemporaryDirectory() as tmp:
            stop = Path(tmp) / 'STOP'
            res = run_multi_agentic(lambda: None, None, [('boom', 'p1'), ('win', 'p2')], ('h1',),
                                    Path(tmp) / 'run', stop, max_steps=3, run_one=fake)
            self.assertEqual(res['winner'], 1)
            self.assertIn('error', res['summaries'][0])
            self.assertTrue(stop.exists())


class CoordinatorPlanTests(unittest.TestCase):
    """build_plan_prompt's marker text ('Write a short plan') is English (current wording) --
    the stale Indonesian responder() in test_agentic_planner would not match it, so these use
    their own minimal responder, same as tests/test_probe.py."""

    def _fake(self, seen_plans):
        def fake(client, llm, objective, paw, lab_hosts, run_dir, stop_file, max_steps, plan=None, **kw):
            Path(run_dir).mkdir(parents=True, exist_ok=True)
            seen_plans.append(plan)
            return {'objective_reached': False}
        return fake

    def test_a_supplied_plan_skips_generation_entirely(self):
        llm = FakeLLM(responder=lambda p: (_ for _ in ()).throw(AssertionError('llm.complete called')))
        seen_plans = []
        with tempfile.TemporaryDirectory() as tmp:
            run_multi_agentic(lambda: None, llm, [('a', 'p1'), ('b', 'p2')], ('h1',), Path(tmp) / 'run',
                              Path(tmp) / 'STOP', max_steps=3, run_one=self._fake(seen_plans),
                              coordinator_plan=['Step one', 'Step two'])
        self.assertEqual(seen_plans, [['Step one', 'Step two'], ['Step one', 'Step two']])

    def test_coordinator_plan_facts_reach_the_generation_prompt(self):
        seen = []

        def responder(prompt):
            seen.append(prompt)
            return 'PLAN:\n1. Use what was found\n2. Finish'

        llm = FakeLLM(responder=responder)
        seen_plans = []
        with tempfile.TemporaryDirectory() as tmp:
            run_multi_agentic(lambda: None, llm, [('a', 'p1'), ('b', 'p2')], ('h1',), Path(tmp) / 'run',
                              Path(tmp) / 'STOP', max_steps=3, run_one=self._fake(seen_plans),
                              coordinator_plan_facts=[('host', 'PROBE-HOST')])
        self.assertTrue(any('PROBE-HOST' in p for p in seen), 'probe facts never reached the plan prompt')
        self.assertEqual(seen_plans, [['Use what was found', 'Finish']] * 2)


if __name__ == '__main__':
    unittest.main()

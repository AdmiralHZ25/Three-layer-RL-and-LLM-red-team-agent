"""Offline tests for the probe pass (red/caldera/probe.py) and the facts-aware plan prompt it feeds.

No network and no LLM server: reuses FakeClient/_link from test_agentic_planner, but with its own
responder() -- the shared one there still matches the pre-English-migration Indonesian prompt text
(see memory: stale Indonesian tests) and would misfire on these plan/choice/done prompts.
Run from the RED_AGENT folder:  python -B -m unittest tests.test_probe -v
"""
import tempfile
import unittest
from pathlib import Path

from red.caldera.agent_loop import run_agentic
from red.caldera.planner import build_plan_prompt
from red.caldera.probe import PROBE_MAX_STEPS, run_probe
from red.llm import FakeLLM
from tests.test_agentic_planner import FakeClient, _link

PLAN = 'PLAN:\n1. Explore\n2. Act on what is found'


def responder(choice='ACTION: 0', seen=None):
    """Answers each kind of prompt by matching text unique to build_plan_prompt/build_choice_prompt/
    build_done_prompt (English, current wording) -- not the stale Indonesian markers in
    test_agentic_planner.responder()."""
    def respond(prompt):
        if seen is not None:
            seen.append(prompt)
        if 'Write a short plan' in prompt:
            return PLAN
        if 'DIRECTLY prove the objective' in prompt:
            return 'DONE: no\nEVIDENCE:'
        return choice
    return respond


class ProbeTests(unittest.TestCase):
    def _run(self, links, outputs, fact_threshold=2, max_steps=5):
        llm = FakeLLM(responder=responder())
        client = FakeClient(links, outputs=outputs)
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / 'probe'
            facts, summary = run_probe(client, llm, 'find things', 'p1', ('lab-vm-1',), run_dir,
                                       Path(tmp) / 'STOP', fact_threshold=fact_threshold, max_steps=max_steps)
        return facts, summary

    def test_stops_once_enough_facts_are_found(self):
        links = [_link('A', tactic='discovery'), _link('B', tactic='discovery'), _link('C', tactic='discovery')]
        outputs = {'A': 'Host Name:   LAB-A', 'B': 'Host Name:   LAB-B', 'C': 'Host Name:   LAB-C'}
        facts, summary = self._run(links, outputs, fact_threshold=2, max_steps=5)
        self.assertEqual(summary['stop'], 'probe_fact_threshold')
        self.assertGreaterEqual(len(facts), 2)
        self.assertLess(summary['steps_sent'], len(links))   # stopped early, not every link was needed

    def test_caps_at_max_steps_when_nothing_is_found(self):
        links = [_link('A', tactic='discovery'), _link('B', tactic='discovery')]
        outputs = {'A': 'no useful output', 'B': 'still nothing'}
        facts, summary = self._run(links, outputs, fact_threshold=5, max_steps=2)
        self.assertEqual(summary['stop'], 'budget_used')
        self.assertEqual(facts, [])

    def test_only_recon_tactic_links_are_offered(self):
        # An impact-tactic link must never be sent during a probe, even if it's the only candidate.
        links = [_link('nuke', tactic='impact', command='echo boom')]
        llm = FakeLLM(responder=responder())
        client = FakeClient(links, outputs={})
        with tempfile.TemporaryDirectory() as tmp:
            facts, summary = run_probe(client, llm, 'find things', 'p1', ('lab-vm-1',), Path(tmp) / 'probe',
                                       Path(tmp) / 'STOP', fact_threshold=1, max_steps=PROBE_MAX_STEPS)
        self.assertEqual(client.submitted, [])
        self.assertEqual(summary['stop'], 'no_allowed_candidate')


class FactsAwarePlanTests(unittest.TestCase):
    def test_facts_are_included_in_the_plan_prompt(self):
        prompt = build_plan_prompt('find a way in', facts=[('host', 'LAB-2'), ('user', 'alice')])
        self.assertIn('LAB-2', prompt)
        self.assertIn('alice', prompt)

    def test_no_facts_means_an_unchanged_prompt(self):
        blind = build_plan_prompt('find a way in')
        self.assertEqual(blind, build_plan_prompt('find a way in', facts=None))
        self.assertEqual(blind, build_plan_prompt('find a way in', facts=[]))

    def test_seed_facts_reach_the_blind_plan_prompt(self):
        seen = []
        llm = FakeLLM(responder=responder(seen=seen))
        client = FakeClient([_link('X')], outputs={'X': 'ok'}, statuses={'X': '0'})
        with tempfile.TemporaryDirectory() as tmp:
            run_agentic(client, llm, 'find a way in', 'p1', ('lab-vm-1',), Path(tmp) / 'run',
                       Path(tmp) / 'STOP', max_steps=1, seed_facts=[('host', 'PROBE-HOST')])
        self.assertTrue(any('PROBE-HOST' in p for p in seen), 'seeded fact never reached a prompt')


if __name__ == '__main__':
    unittest.main()

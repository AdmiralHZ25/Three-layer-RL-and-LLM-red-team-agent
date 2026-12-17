"""Stage router for the Caldera loop (red/caldera/stage_router.py) and its use by MultiRlChooser and the agent loop.

Offline: fake agents for the chooser, and FakeClient/FakeLLM for the loop. No Caldera server, no Ollama, no torch.
Run from the RED_AGENT folder:  python -B -m unittest tests.test_stage_router -v
"""
import tempfile
import threading
import time
import unittest
from pathlib import Path

from red.caldera.agent_loop import run_agentic
from red.caldera.choosers import MultiRlChooser
from red.caldera.stage_router import (CATEGORY_TACTICS, StageProgress, category_of, route_stage, stage_candidates,
                                     stage_links, stage_open)
from red.llm import FakeLLM
from tests.test_agentic_planner import FakeClient, _link
from tests.test_multi_rl_chooser import _FakeAgent, _Link
from tests.test_probe import responder


class RouteStageTests(unittest.TestCase):
    def test_no_foothold_is_recon(self):
        self.assertEqual(route_stage(False, False, False)[0], 'recon')
        self.assertEqual(route_stage(False, True, True)[0], 'recon')

    def test_foothold_but_nothing_learned_is_recon(self):
        self.assertEqual(route_stage(True, False, False)[0], 'recon')

    def test_foothold_and_learned_but_not_elevated_is_advance(self):
        self.assertEqual(route_stage(True, True, False)[0], 'advance')

    def test_elevated_before_advance_is_still_advance(self):
        self.assertEqual(route_stage(True, True, True, advance_done=False)[0], 'advance')

    def test_impact_needs_advance_done_and_elevated(self):
        self.assertEqual(route_stage(True, True, True, advance_done=True)[0], 'impact')
        self.assertEqual(route_stage(True, True, False, advance_done=True)[0], 'advance')

    def test_every_stage_has_a_reason(self):
        for args in [(False, False, False), (True, False, False), (True, True, False), (True, True, True)]:
            self.assertTrue(route_stage(*args)[1])


class CategoryTests(unittest.TestCase):
    def test_categories_are_disjoint(self):
        seen = [t for tactics in CATEGORY_TACTICS.values() for t in tactics]
        self.assertEqual(len(seen), len(set(seen)))

    def test_known_tactics_map_to_their_category(self):
        self.assertEqual(category_of('discovery'), 'recon')
        self.assertEqual(category_of('Lateral-Movement'), 'advance')
        self.assertEqual(category_of('exfiltration'), 'impact')

    def test_multiple_and_unknown_belong_to_no_category(self):
        self.assertIsNone(category_of('multiple'))
        self.assertIsNone(category_of('not-a-tactic'))
        self.assertIsNone(category_of(''))

    def test_stage_links_keeps_only_that_category_in_order(self):
        links = [_Link('impact'), _Link('discovery'), _Link('execution'), _Link('exfiltration')]
        self.assertEqual([l.tactic for l in stage_links(links, 'impact')], ['impact', 'exfiltration'])
        self.assertEqual([l.tactic for l in stage_links(links, 'recon')], ['discovery'])


_ONE = [[1.0, 1.0]]          # one eligible candidate, both heads agree: the gate passes (theta 0, delta 1)


class MultiRlChooserStageTests(unittest.TestCase):
    def test_stage_routes_to_its_own_specialist(self):
        chooser = MultiRlChooser({'recon': _FakeAgent(_ONE), 'advance': _FakeAgent([[9.0, 9.0], [9.0, 9.0]])},
                                 theta=0.0, delta=1.0)
        links = [_Link('discovery'), _Link('lateral-movement')]
        idx, info = chooser.choose(links, stage='recon', tick=1, horizon=10)
        self.assertEqual(idx, 0)                                  # only the recon candidate is eligible
        self.assertEqual((info['stage'], info['requested_stage']), ('recon', 'recon'))

    def test_stage_without_specialist_uses_general(self):
        chooser = MultiRlChooser({'general': _FakeAgent(_ONE)}, theta=0.0, delta=1.0)
        idx, info = chooser.choose([_Link('impact')], stage='impact', tick=1, horizon=10)
        self.assertEqual(idx, 0)
        self.assertEqual(info['stage'], 'general')

    def test_no_candidate_in_stage_gives_no_rl_choice(self):
        chooser = MultiRlChooser({'recon': _FakeAgent(_ONE)}, theta=0.0, delta=1.0)
        idx, info = chooser.choose([_Link('lateral-movement')], stage='recon', tick=1, horizon=10)
        self.assertIsNone(idx)

    def test_no_specialist_and_no_general_gives_no_rl_choice(self):
        chooser = MultiRlChooser({'advance': _FakeAgent(_ONE)}, theta=0.0, delta=1.0)
        idx, _ = chooser.choose([_Link('discovery')], stage='recon', tick=1, horizon=10)
        self.assertIsNone(idx)


class StageLoopTests(unittest.TestCase):
    """The agent loop offers only the current category, and moves on once the agent has a foothold."""

    def _run(self, links, outputs, max_steps):
        client = FakeClient(links, outputs=outputs)
        llm = FakeLLM(responder=responder(choice='ACTION: 0'))
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_agentic(client, llm, 'find things', 'p1', ('lab-vm-1',), Path(tmp) / 'run',
                                  Path(tmp) / 'STOP', max_steps, plan=['Explore', 'Act'])
        return client, summary

    def test_recon_first_then_advance_after_a_successful_step(self):
        links = [_link('A', tactic='discovery', command='whoami'),
                 _link('B', tactic='lateral-movement', command='whoami')]
        client, summary = self._run(links, {'A': 'Host Name: LAB-A'}, max_steps=2)
        self.assertEqual(client.submitted, ['A', 'B'])
        self.assertEqual(summary['stage_steps'], {'recon': 1, 'advance': 1})

    def test_empty_stage_never_falls_back_to_every_link(self):
        # No foothold yet, so the run is in recon, and there is no recon link. Advance links must not be sent.
        links = [_link('B', tactic='lateral-movement', command='whoami')]
        client, summary = self._run(links, {}, max_steps=1)
        self.assertEqual(client.submitted, [])
        self.assertEqual(summary['stop'], 'stage_no_candidate: recon')


class ParallelGateTests(unittest.TestCase):
    """Paths of one run share a StageProgress. A path whose category is closed waits until the run reaches it."""

    def _run(self, links, progress, path_stage, outputs=None, wait_s=5.0):
        client = FakeClient(links, outputs=outputs or {})
        llm = FakeLLM(responder=responder(choice='ACTION: 0'))
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_agentic(client, llm, 'find things', 'p1', ('lab-vm-1',), Path(tmp) / 'run',
                                  Path(tmp) / 'STOP', 1, plan=['Explore', 'Act'], stage_gate=progress,
                                  path_stage=path_stage, stage_wait_s=wait_s, stage_poll_s=0.05)
        return client, summary

    def test_stage_open_order(self):
        self.assertTrue(stage_open('recon', 'impact'))
        self.assertTrue(stage_open('advance', 'advance'))
        self.assertFalse(stage_open('advance', 'recon'))
        self.assertFalse(stage_open('impact', 'advance'))

    def test_progress_follows_success_and_privilege(self):
        p = StageProgress()
        self.assertEqual(p.stage(), 'recon')
        p.note_learned(True)
        p.note_success('discovery')
        self.assertEqual(p.stage(), 'advance')
        p.note_success('privilege-escalation')
        self.assertEqual(p.stage(), 'impact')

    def test_closed_impact_path_stops_at_once_when_no_path_can_open_it(self):
        progress = StageProgress()
        links = [_link('C', tactic='impact', command='whoami')]
        client, summary = self._run(links, progress, 'impact')
        self.assertEqual(client.submitted, [])
        self.assertTrue(summary['stop'].startswith('stage_closed: impact'))
        self.assertEqual((progress.running, progress.waiting), (0, 0))   # the path cleaned up after itself

    def test_advance_path_acts_once_the_run_has_a_foothold(self):
        progress = StageProgress()
        progress.note_learned(True)
        progress.note_success('discovery')
        links = [_link('B', tactic='lateral-movement', command='whoami')]
        client, summary = self._run(links, progress, 'advance')
        self.assertEqual(client.submitted, ['B'])
        self.assertEqual(summary['stage_steps'], {'advance': 1})

    def test_waiting_advance_path_opens_when_another_path_gets_a_foothold(self):
        progress = StageProgress()
        progress.start()                            # the recon path, still running and not waiting
        links = [_link('B', tactic='lateral-movement', command='whoami')]

        def recon_succeeds():
            time.sleep(0.3)
            progress.note_learned(True)
            progress.note_success('discovery')
        threading.Thread(target=recon_succeeds).start()
        client, summary = self._run(links, progress, 'advance', wait_s=10.0)
        progress.finish()
        self.assertEqual(client.submitted, ['B'])
        self.assertFalse(str(summary.get('stop') or '').startswith('stage_closed'))

    def test_waiting_path_gives_up_after_its_wait_limit(self):
        progress = StageProgress()
        progress.start()                            # another path keeps running, so the path is not stalled
        links = [_link('C', tactic='impact', command='whoami')]
        client, summary = self._run(links, progress, 'impact', wait_s=0.2)
        progress.finish()
        self.assertEqual(client.submitted, [])
        self.assertIn('not open after', summary['stop'])



class StageCandidatesTests(unittest.TestCase):
    def test_uses_the_stage_when_it_has_links(self):
        links = [_Link('discovery'), _Link('impact')]
        self.assertEqual(stage_candidates(links, 'impact')[0], 'impact')

    def test_falls_back_to_the_nearest_earlier_category(self):
        links = [_Link('discovery')]
        self.assertEqual(stage_candidates(links, 'impact')[0], 'recon')

    def test_no_fallback_to_later_or_unknown_links(self):
        links = [_Link('impact'), _Link('multiple')]
        self.assertEqual(stage_candidates(links, 'recon'), (None, []))


class SuccessCountsTests(unittest.TestCase):
    def test_an_empty_output_does_not_give_a_foothold(self):
        p = StageProgress()
        p.note_learned(True)
        p.note_success('discovery', ok=False)
        self.assertEqual(p.stage(True), 'recon')

    def test_an_advance_success_is_needed_before_impact(self):
        p = StageProgress()
        p.note_learned(True)
        p.note_success('discovery', ok=True)
        p.note_success('privilege-escalation', ok=False)
        self.assertEqual(p.stage(True), 'advance')
        p.note_success('execution', ok=True)
        self.assertEqual(p.stage(True), 'impact')


if __name__ == '__main__':
    unittest.main()

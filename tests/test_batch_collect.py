"""Offline tests for batch_collect.py's own orchestration logic: agent picking, objective rotation,
per-session error isolation, single-vs-parallel dispatch. Not an end-to-end Caldera test -- that is
what run_menu.py's run_single_session/run_parallel_session are for (tested via the rest of the
suite, e.g. test_agentic_planner.py and test_multi_agent.py); this file mocks them directly so it
never touches a real client, LLM, or Ollama.
Run from the RED_AGENT folder:  python -B -m unittest tests.test_batch_collect -v
"""
import sys
import unittest
from contextlib import contextmanager
from unittest import mock

import batch_collect


class PickAgentTests(unittest.TestCase):
    def test_prefers_the_configured_paw(self):
        client = mock.Mock()
        client.list_agents.return_value = [{'paw': 'a', 'status': 'alive'}, {'paw': 'b', 'status': 'alive'}]
        with mock.patch('red.config.CALDERA_PAW', 'b'):
            self.assertEqual(batch_collect._pick_agent(client)['paw'], 'b')

    def test_falls_back_to_the_first_alive_agent(self):
        client = mock.Mock()
        client.list_agents.return_value = [{'paw': 'a', 'status': 'dead'}, {'paw': 'b', 'status': 'alive'}]
        with mock.patch('red.config.CALDERA_PAW', ''):
            self.assertEqual(batch_collect._pick_agent(client)['paw'], 'b')

    def test_falls_back_to_the_first_agent_when_none_are_alive(self):
        client = mock.Mock()
        client.list_agents.return_value = [{'paw': 'a', 'status': 'dead'}]
        with mock.patch('red.config.CALDERA_PAW', ''):
            self.assertEqual(batch_collect._pick_agent(client)['paw'], 'a')

    def test_exits_when_the_server_has_no_agents(self):
        client = mock.Mock()
        client.list_agents.return_value = []
        with self.assertRaises(SystemExit):
            batch_collect._pick_agent(client)


@contextmanager
def _batch_env(argv):
    """Patches everything main() touches before it ever reaches a real client/LLM/Ollama, and
    gives it one alive fake agent."""
    with mock.patch.object(sys, 'argv', ['batch_collect.py'] + list(argv)), \
         mock.patch('batch_collect.time.sleep'), \
         mock.patch('red.config.CALDERA_URL', 'http://x'), \
         mock.patch('red.config.CALDERA_API_KEY', 'k'), \
         mock.patch('run_menu.check_ollama', return_value=True), \
         mock.patch('red.caldera.client.CalderaClient') as client_cls, \
         mock.patch('red.llm.make_llm'), mock.patch('red.llm.make_llm_api'):
        client_cls.return_value.list_agents.return_value = [
            {'paw': 'p1', 'host': 'h1', 'status': 'alive', 'privilege': 'User'}]
        yield


class MainLoopTests(unittest.TestCase):
    def test_parallel_sessions_rotate_through_default_objectives(self):
        seen = []

        def fake_parallel(client, C, agents, objective, llm, llm_api, make_rl_chooser=None, run_label=None, **kw):
            seen.append(objective)
            return {'winner': 0 if len(seen) == 1 else None}

        with mock.patch('run_menu.run_parallel_session', side_effect=fake_parallel), \
             mock.patch('run_menu._load_rl_chooser', return_value=None), \
             _batch_env(['--sessions', '3', '--llm-only']):
            batch_collect.main()
        self.assertEqual(seen, batch_collect.DEFAULT_OBJECTIVES[:3])

    def test_a_failing_session_does_not_stop_the_batch(self):
        calls = []

        def fake_parallel(client, C, agents, objective, llm, llm_api, make_rl_chooser=None, run_label=None, **kw):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError('lab down')
            return {'winner': None}

        with mock.patch('run_menu.run_parallel_session', side_effect=fake_parallel), \
             mock.patch('run_menu._load_rl_chooser', return_value=None), \
             _batch_env(['--sessions', '2', '--llm-only']):
            batch_collect.main()   # must not raise even though session 1 does
        self.assertEqual(len(calls), 2)   # session 2 still ran

    def test_single_path_flag_calls_run_single_session_not_parallel(self):
        single_calls, parallel_calls = [], []

        def fake_single(client, C, agent, objective, use_rl=False, rl_chooser=None,
                        record_experience=True, run_label=None, **kw):
            single_calls.append(objective)
            return {'objective_reached': False}

        with mock.patch('run_menu.run_single_session', side_effect=fake_single), \
             mock.patch('run_menu.run_parallel_session', side_effect=lambda *a, **kw: parallel_calls.append(1)), \
             mock.patch('run_menu._load_rl_chooser', return_value=None), \
             _batch_env(['--sessions', '1', '--single', '--llm-only']):
            batch_collect.main()
        self.assertEqual(len(single_calls), 1)
        self.assertEqual(parallel_calls, [])

    def test_a_fixed_objective_overrides_rotation(self):
        seen = []

        def fake_parallel(client, C, agents, objective, llm, llm_api, make_rl_chooser=None, run_label=None, **kw):
            seen.append(objective)
            return {'winner': None}

        with mock.patch('run_menu.run_parallel_session', side_effect=fake_parallel), \
             mock.patch('run_menu._load_rl_chooser', return_value=None), \
             _batch_env(['--sessions', '2', '--llm-only', '--objective', 'do the thing']):
            batch_collect.main()
        self.assertEqual(seen, ['do the thing', 'do the thing'])

    def test_llm_only_flag_never_builds_an_rl_chooser(self):
        rl_factory_calls = []

        def fake_parallel(client, C, agents, objective, llm, llm_api, make_rl_chooser=None, run_label=None, **kw):
            self_test.assertIsNone(make_rl_chooser)
            return {'winner': None}

        self_test = self
        with mock.patch('run_menu.run_parallel_session', side_effect=fake_parallel), \
             mock.patch('run_menu._load_rl_chooser', side_effect=lambda: rl_factory_calls.append(1)), \
             _batch_env(['--sessions', '1', '--llm-only']):
            batch_collect.main()
        self.assertEqual(rl_factory_calls, [])   # --llm-only never even calls _load_rl_chooser


if __name__ == '__main__':
    unittest.main()

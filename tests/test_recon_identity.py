"""Recon facts: Windows profile paths in outputs, and the agent's own identity from the Caldera agent record."""
import unittest

from red.caldera.ability_memory import AbilityMemory
from red.caldera.facts import extract_facts, identity_facts
from red.caldera.stage_pipeline import _seed_identity_facts
from red.caldera.state_manager import EnvironmentStateManager


def _users(text):
    return [value for kind, value in extract_facts(text) if kind == 'user']


class ProfilePathFactsTests(unittest.TestCase):
    def test_user_from_directory_listing(self):
        text = 'Directory: C:\\Users\\victim\\Desktop\nMode LastWriteTime Length Name\n-a---- 0 open-ports.txt'
        self.assertEqual(_users(text), ['victim'])

    def test_user_from_failure_message_path(self):
        text = 'Check C:\\Users\\victim\\AppData\\Local\\Temp\\MpCmdRun.log for more information'
        self.assertEqual(_users(text), ['victim'])

    def test_user_from_userprofile_env_line_is_lower_cased(self):
        self.assertEqual(_users('USERPROFILE=C:\\Users\\Alice'), ['alice'])

    def test_system_profiles_are_not_users(self):
        for name in ('Public', 'Default', 'All Users'):
            with self.subTest(profile=name):
                self.assertEqual(_users(f'C:\\Users\\{name}\\Desktop'), [])

    def test_profile_name_with_space_is_not_cut_short(self):
        self.assertEqual(_users('C:\\Users\\John Smith\\Desktop'), [])

    def test_plain_text_without_profile_path_gives_no_user(self):
        self.assertEqual(_users('There were a total of 0 open ports out of 0 ports tested.'), [])


class IdentityFactsTests(unittest.TestCase):
    def test_agent_record_gives_host_ip_and_account(self):
        agent = {
            'paw': 'mwcjuz', 'host': 'DESKTOP-37SB23V', 'username': 'victim',
            'host_ip_addrs': ['192.168.56.20', '127.0.0.1'],
        }
        self.assertEqual(identity_facts(agent), [
            ('host', 'DESKTOP-37SB23V'),
            ('ip', '192.168.56.20'),
            ('user', 'victim'),
        ])

    def test_missing_or_malformed_fields_are_skipped(self):
        self.assertEqual(identity_facts({'host': 'x y', 'username': 'unknown', 'host_ip_addrs': None}), [])

    def test_non_mapping_gives_nothing(self):
        self.assertEqual(identity_facts(None), [])


class _FakeClient:
    def __init__(self, agents=None, error=None):
        self._agents = agents or []
        self._error = error

    def list_agents(self):
        if self._error is not None:
            raise self._error
        return self._agents


class SeedIdentityTests(unittest.TestCase):
    AGENT = {
        'paw': 'mwcjuz', 'host': 'DESKTOP-37SB23V', 'username': 'victim', 'host_ip_addrs': ['192.168.56.20'],
    }

    def _state(self):
        return EnvironmentStateManager(['DESKTOP-37SB23V'], initial_privilege='User', ability_memory=AbilityMemory())

    def test_seeds_state_facts_for_the_paw(self):
        state = self._state()
        added = _seed_identity_facts(_FakeClient([self.AGENT]), state, 'mwcjuz', log=lambda *_: None)
        self.assertEqual(added, 3)
        self.assertEqual(state.snapshot()['facts_count'], 3)
        facts = {tuple(f) for f in state.snapshot()['facts']}
        self.assertIn(('user', 'victim'), facts)
        self.assertIn(('host', 'DESKTOP-37SB23V'), facts)

    def test_unknown_paw_adds_nothing(self):
        state = self._state()
        added = _seed_identity_facts(_FakeClient([self.AGENT]), state, 'nope', log=lambda *_: None)
        self.assertEqual(added, 0)
        self.assertEqual(state.snapshot()['facts_count'], 0)

    def test_caldera_error_is_logged_and_does_not_raise(self):
        state = self._state()
        messages = []
        added = _seed_identity_facts(_FakeClient(error=RuntimeError('connection refused')), state, 'mwcjuz',
                                     log=messages.append)
        self.assertEqual(added, 0)
        self.assertEqual(state.snapshot()['facts_count'], 0)
        self.assertTrue(any('could not read the agent record' in m for m in messages))


if __name__ == '__main__':
    unittest.main()

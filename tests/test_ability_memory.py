"""Ability outcomes: what counts as success, families of names, domain abilities, and what is kept across runs.

Offline. Run from the RED_AGENT folder:  python -B -m unittest tests.test_ability_memory -v
"""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from red.caldera.ability_memory import AbilityMemory, family_key, is_domain_ability, is_timeout_status, outcome_ok
from red.caldera.planner import build_plan_prompt
from red.caldera.probe import run_probe
from red.llm import FakeLLM
from tests.test_agentic_planner import FakeClient
from tests.test_agentic_planner import _link as full_link


def _link(ability_id, name):
    return SimpleNamespace(ability_id=ability_id, name=name, tactic='discovery')


class OutcomeTests(unittest.TestCase):
    def test_status_zero_with_output_is_a_success(self):
        self.assertTrue(outcome_ok('0', 'Name Description'))

    def test_status_zero_with_empty_output_is_not_a_success(self):
        self.assertFalse(outcome_ok('0', ''))
        self.assertFalse(outcome_ok('0', '   \n'))

    def test_failure_text_is_not_a_success_even_with_status_zero(self):
        self.assertFalse(outcome_ok('0', 'Access is denied.'))
        self.assertFalse(outcome_ok('0', "get-ADPrincipal : The term 'x' is not recognized as a cmdlet"))

    def test_timeout_and_error_statuses_are_not_successes(self):
        self.assertFalse(outcome_ok('124', 'Timeout reached, process killed'))
        self.assertFalse(outcome_ok('1', 'some output'))


class FamilyTests(unittest.TestCase):
    def test_platform_and_scope_words_do_not_split_a_family(self):
        self.assertEqual(family_key('Basic Permission Groups Discovery Windows (Local)'),
                         family_key('Permission Groups Discovery PowerShell (Domain)'))

    def test_different_abilities_are_different_families(self):
        self.assertNotEqual(family_key('Hostname Discovery (Windows)'), family_key('Enumerate all accounts (Local)'))

    def test_domain_abilities_are_recognised(self):
        self.assertTrue(is_domain_ability('Enumerate all accounts (Domain)'))
        self.assertTrue(is_domain_ability('Get-DomainUser with PowerView'))
        self.assertFalse(is_domain_ability('Hostname Discovery (Windows)'))


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / 'ability_outcomes.json'

    def tearDown(self):
        self._tmp.cleanup()

    def test_two_timeouts_and_no_success_block_the_ability_in_later_runs(self):
        first = AbilityMemory(path=self.path)
        first.record('X', 'Hostname Discovery (Windows)', '124', 'Timeout reached, process killed')
        self.assertFalse(first.blocked_across_runs('X'))
        first.record('X', 'Hostname Discovery (Windows)', '124', 'Timeout reached, process killed')
        later = AbilityMemory(path=self.path)                 # a new run reads the saved file
        self.assertTrue(later.blocked_across_runs('X'))

    def test_one_success_clears_the_block(self):
        m = AbilityMemory(path=self.path)
        m.record('X', 'n', '124', 'Timeout reached')
        m.record('X', 'n', '124', 'Timeout reached')
        m.record('X', 'n', '0', 'Host Name: LAB')
        self.assertFalse(m.blocked_across_runs('X'))

    def test_the_file_is_valid_json(self):
        AbilityMemory(path=self.path).record('X', 'n', '0', 'out')
        self.assertIn('X', json.loads(self.path.read_text(encoding='utf-8')))

    def test_a_family_that_failed_in_this_run_is_refused(self):
        m = AbilityMemory()
        self.assertEqual(m.blocked_reason(_link('B', 'Permission Groups Discovery PowerShell (Domain)'),
                                          {family_key('Permission Groups Discovery Windows (Local)')}),
                         'same family failed in this run')

    def test_domain_abilities_are_refused_unless_the_lab_is_a_domain(self):
        link = _link('D', 'Enumerate all accounts (Domain)')
        self.assertIsNotNone(AbilityMemory().blocked_reason(link, set()))
        self.assertIsNone(AbilityMemory(allow_domain=True).blocked_reason(link, set()))

    def test_a_normal_ability_is_not_refused(self):
        self.assertIsNone(AbilityMemory().blocked_reason(_link('H', 'Hostname Discovery (Windows)'), set()))

    def test_client_wait_timeout_string_counts_as_timeout(self):
        self.assertTrue(is_timeout_status('124'))
        self.assertTrue(is_timeout_status('timeout'))
        self.assertFalse(is_timeout_status('1'))
        m = AbilityMemory(path=self.path)
        m.record('T', 'Slow Scan', 'timeout', '')
        m.record('T', 'Slow Scan', 'timeout', '')
        self.assertTrue(AbilityMemory(path=self.path).blocked_across_runs('T'))

    def test_probe_uses_and_updates_ability_memory(self):
        mem = AbilityMemory(path=self.path)
        mem.record('OLD_BAD', 'Slow Scan', 'timeout', '')
        mem.record('OLD_BAD', 'Slow Scan', 'timeout', '')
        links = [
            full_link('OLD_BAD', name='Slow Scan', tactic='discovery'),
            full_link('GOOD', name='Hostname Discovery', tactic='discovery'),
        ]
        client = FakeClient(links, outputs={'GOOD': 'Host Name: LAB-1'}, statuses={'GOOD': '0'})
        llm = FakeLLM(responder=lambda p: 'ACTION: 0' if 'Choose up to' in p else 'DONE: no\nEVIDENCE:')
        with tempfile.TemporaryDirectory() as run_tmp:
            run_probe(client, llm, 'discover host', 'p1', ('lab-vm-1',), Path(run_tmp) / 'probe',
                      Path(run_tmp) / 'STOP', max_steps=1, ability_memory=mem, log=lambda _: None)
        self.assertEqual(client.submitted, ['GOOD'])
        saved = json.loads(self.path.read_text(encoding='utf-8'))
        self.assertEqual(saved['GOOD']['ok'], 1)


class PlannerHostTests(unittest.TestCase):
    def test_the_plan_prompt_names_the_only_lab_host(self):
        prompt = build_plan_prompt('find the host name', lab_hosts=('DESKTOP-37SB23V',))
        self.assertIn('The only host in scope is: DESKTOP-37SB23V', prompt)

    def test_without_lab_hosts_the_prompt_is_unchanged(self):
        self.assertEqual(build_plan_prompt('find the host name'), build_plan_prompt('find the host name', lab_hosts=None))


if __name__ == '__main__':
    unittest.main()

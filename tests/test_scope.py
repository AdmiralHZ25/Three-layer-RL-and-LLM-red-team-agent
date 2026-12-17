"""Scope checks for Caldera links: the host field and the command text (see red/caldera/scope.py).

Run from the RED_AGENT folder:  python -B -m unittest tests.test_scope -v
"""
import base64
import tempfile
import unittest
from pathlib import Path

from red.caldera.agent_loop import _sendable_verdict
from red.caldera.models import PotentialLink
from red.caldera.probe import run_probe
from red.caldera.scope import Scope, ScopeViolation, command_targets
from red.llm import FakeLLM
from tests.test_agentic_planner import FakeClient, _link
from tests.test_probe import responder

LAB = ('DESKTOP-37SB23V', '192.168.56.20')


def link(command='whoami', target='DESKTOP-37SB23V', ability='A1'):
    return PotentialLink(paw='p1', ability_id=ability, command=command, target=target)


def scope():
    return Scope(paw='p1', lab_hosts=LAB, allowed_abilities=frozenset({'A1'}), max_steps=5,
                 stop_file=Path('/nonexistent/STOP'))


class CommandTargetTests(unittest.TestCase):
    def test_finds_ipv4_address(self):
        self.assertEqual(command_targets('ping 10.9.9.9'), {'10.9.9.9'})

    def test_ip_followed_by_a_full_stop_is_still_found(self):
        self.assertEqual(command_targets('connect to 10.9.9.9.'), {'10.9.9.9'})

    def test_version_number_is_not_an_address(self):
        self.assertEqual(command_targets('echo 6.1.7601.0'), set())

    def test_finds_unc_share_host(self):
        self.assertEqual(command_targets(r'dir \\FILESRV01\c$'), {'filesrv01'})

    def test_escaped_windows_path_is_not_a_unc_host(self):
        # stock abilities write paths with doubled backslashes; C:\\Windows is a local path, not a host
        self.assertEqual(command_targets(r'C:\\Windows\\System32\\calc.exe'), set())

    def test_finds_remote_computer_argument(self):
        self.assertEqual(command_targets('Invoke-Command -ComputerName DC02 -ScriptBlock {whoami}'), {'dc02'})

    def test_base64_command_is_decoded_before_the_scan(self):
        encoded = base64.b64encode(b'ping 10.9.9.9').decode('ascii')
        self.assertEqual(command_targets(encoded), {'10.9.9.9'})


class CheckLinkTests(unittest.TestCase):
    def test_lab_ip_in_command_is_allowed(self):
        scope().check_link(link('ping 192.168.56.20'))

    def test_loopback_in_command_is_allowed(self):
        scope().check_link(link('curl 127.0.0.1:8080'))

    def test_other_ip_in_command_is_refused(self):
        with self.assertRaisesRegex(ScopeViolation, '10.9.9.9'):
            scope().check_link(link('ping 10.9.9.9'))

    def test_base64_command_with_other_ip_is_refused(self):
        encoded = base64.b64encode(b'ping 10.9.9.9').decode('ascii')
        with self.assertRaisesRegex(ScopeViolation, '10.9.9.9'):
            scope().check_link(link(encoded))

    def test_unc_share_on_other_host_is_refused(self):
        with self.assertRaisesRegex(ScopeViolation, 'filesrv01'):
            scope().check_link(link(r'dir \\FILESRV01\c$'))

    def test_remote_computer_on_other_host_is_refused(self):
        with self.assertRaisesRegex(ScopeViolation, 'dc02'):
            scope().check_link(link('Invoke-Command -ComputerName DC02 -ScriptBlock {whoami}'))

    def test_remote_computer_on_lab_host_is_allowed(self):
        scope().check_link(link('Invoke-Command -ComputerName DESKTOP-37SB23V -ScriptBlock {whoami}'))

    def test_host_outside_the_lab_is_refused(self):
        with self.assertRaisesRegex(ScopeViolation, '10.9.9.9 is not a lab host'):
            scope().check_link(link('whoami', target='10.9.9.9'))

    def test_empty_host_with_clean_command_is_allowed(self):
        scope().check_link(link('whoami', target=''))

    def test_empty_host_with_off_scope_command_is_refused(self):
        with self.assertRaisesRegex(ScopeViolation, '10.9.9.9'):
            scope().check_link(link('ping 10.9.9.9', target=''))

    def test_ability_outside_the_allow_list_is_refused(self):
        with self.assertRaisesRegex(ScopeViolation, 'allow-list'):
            scope().check_link(link('whoami', ability='ZZ'))


class ScreenAgreesWithScopeTests(unittest.TestCase):
    """The agent's safety screen and Scope.check_link must give the same answer for the same link."""

    SAMPLES = [
        link('whoami'),
        link('whoami', target=''),
        link('whoami', target='10.9.9.9'),
        link('ping 10.9.9.9'),
        link('ping 10.9.9.9', target=''),
        link('ping 192.168.56.20'),
        link(r'dir \\FILESRV01\c$'),
        link('Invoke-Command -ComputerName DC02 -ScriptBlock {whoami}'),
    ]

    def test_screen_and_scope_agree_on_every_sample(self):
        for sample in self.SAMPLES:
            with self.subTest(command=sample.command, target=sample.target):
                accepted = _sendable_verdict(sample, LAB)['accepted']
                try:
                    scope().check_link(sample)
                    allowed = True
                except ScopeViolation:
                    allowed = False
                self.assertEqual(accepted, allowed)

    def test_screen_gives_the_reason_for_a_command_refusal(self):
        verdict = _sendable_verdict(link('ping 10.9.9.9', target=''), LAB)
        self.assertFalse(verdict['accepted'])
        self.assertEqual(verdict['reason'], 'off-scope-command')


class LoopScopeTests(unittest.TestCase):
    """End to end, LLM-only mode: an off-scope pick is dropped and the run goes on; it does not end the run."""

    def _probe(self, links, choice):
        client = FakeClient(links, outputs={})
        llm = FakeLLM(responder=responder(choice=choice))
        with tempfile.TemporaryDirectory() as tmp:
            _facts, summary = run_probe(client, llm, 'find things', 'p1', ('lab-vm-1',), Path(tmp) / 'probe',
                                        Path(tmp) / 'STOP', fact_threshold=5, max_steps=1)
        return client, summary

    def test_off_scope_pick_is_dropped_and_the_lab_pick_is_sent(self):
        links = [_link('A', tactic='discovery', command='whoami'),
                 _link('B', tactic='discovery', command='ping 10.9.9.9')]
        client, summary = self._probe(links, choice='ACTION: 0, 1')
        self.assertEqual(client.submitted, ['A'])
        self.assertFalse(summary['stop'].startswith('scope:'))

    def test_only_an_off_scope_pick_sends_nothing_and_is_not_a_scope_stop(self):
        links = [_link('A', tactic='discovery', command='whoami'),
                 _link('B', tactic='discovery', command='ping 10.9.9.9')]
        client, summary = self._probe(links, choice='ACTION: 1')
        self.assertEqual(client.submitted, [])
        self.assertFalse(summary['stop'].startswith('scope:'))


if __name__ == '__main__':
    unittest.main()

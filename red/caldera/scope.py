"""Scope of an unattended Caldera run.

The scope is the approval, given in advance: only abilities in the allow-list and hosts in the lab list may be sent.
The run also stops at its step budget, or as soon as the STOP file exists.

A link is checked in two places:
  - its host (Caldera's ``host`` field), which must be a lab host, or empty for a global action (the link then runs
    on the paw, which the run already checks);
  - the text of its command, which must not point at a host outside the lab. The text is scanned for IPv4 addresses,
    UNC share hosts (\\\\host\\share) and PowerShell remote-target arguments (-ComputerName X).
The command scan is a text check, not a parser. It cannot see a name that is built at run time (string joins,
variables), so the ability allow-list is still the main limit.
"""
import base64
import re
from dataclasses import dataclass
from pathlib import Path

MAX_STEPS_LIMIT = 20

_BASE64 = re.compile(r'^[A-Za-z0-9+/=]+$')
_OCTET = r'(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)'
_IPV4 = re.compile(rf'(?<![\d.])(?:{_OCTET}\.){{3}}{_OCTET}(?!\d|\.\d)')
_UNC_HOST = re.compile(r'(?:^|(?<=[\s"\'(=,;]))\\\\([A-Za-z0-9._-]+)\\')   # \\host\ at the start of a word, not C:\\Windows
_REMOTE_ARG = re.compile(r'-(?:ComputerName|Computer|Server|CN)\s+[\'"]?([A-Za-z0-9._-]+)', re.I)
LOCAL_TARGETS = frozenset({'localhost', '.', '0.0.0.0', '::1'})


class ScopeViolation(RuntimeError):
    pass


def plain_command(text):
    """The command as plain text. Caldera may keep a command as base64; then it is decoded. Other text is returned
    unchanged. The command that is sent to Caldera is never changed by this."""
    value = (text or '').strip()
    if len(value) >= 8 and len(value) % 4 == 0 and _BASE64.match(value):
        try:
            return base64.b64decode(value, validate=True).decode('utf-8')
        except (ValueError, UnicodeDecodeError):
            return text or ''
    return text or ''


def command_targets(command):
    """Hosts and IPv4 addresses a command points at, in lower case. Both the text as sent and its decoded form are read,
    so a base64 command cannot hide a target."""
    found = set()
    for text in {command or '', plain_command(command)}:
        found.update(_IPV4.findall(text))
        found.update(_UNC_HOST.findall(text))
        found.update(_REMOTE_ARG.findall(text))
    return {target.lower() for target in found}


def scope_problem(link, lab_hosts):
    """Why a link is outside the lab, as (kind, detail), or None when it may be sent. ``kind`` is 'host' or 'command'.

    Scope.check_link and the agent's safety screen both use this function, so they cannot disagree about a link."""
    lab = {h.lower() for h in lab_hosts}
    host = (getattr(link, 'target', '') or '').lower()
    if host and host not in lab:
        return ('host', f'host {link.target} is not a lab host')
    for target in sorted(command_targets(getattr(link, 'command', ''))):
        if target in lab or target in LOCAL_TARGETS or target.startswith('127.'):
            continue
        return ('command', f'command points at {target}, which is not a lab host')
    return None


@dataclass(frozen=True)
class Scope:
    paw: str
    lab_hosts: tuple
    allowed_abilities: frozenset
    max_steps: int
    stop_file: Path

    def __post_init__(self):
        if not 1 <= self.max_steps <= MAX_STEPS_LIMIT:
            raise ValueError(f'max_steps must be between 1 and {MAX_STEPS_LIMIT}')
        if not self.allowed_abilities:
            raise ValueError('the ability allow-list is empty')
        if not self.lab_hosts:
            raise ValueError('the lab host list is empty')

    def check_link(self, link):
        """Refuse a link whose ability, host or command is outside the scope. Raises ScopeViolation."""
        if link.ability_id not in self.allowed_abilities:
            raise ScopeViolation(f'ability {link.ability_id} is not in the allow-list')
        problem = scope_problem(link, self.lab_hosts)
        if problem is not None:
            raise ScopeViolation(problem[1])

    def stop_requested(self):
        return self.stop_file.exists()

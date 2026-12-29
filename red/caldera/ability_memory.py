"""What the agent learns about abilities: timeouts and errors, kept within a run and across runs.

Why: in the smoke tests the agent picked the same discovery abilities again and again, and many of them hung until
Caldera killed them (status 124, "Timeout reached, process killed"). This module gives the loop three rules:
  1. Within a run, once an ability times out or its command is missing, every ability with the same family of name is
     not offered again in that run. A family is the name without the platform and scope words, so the local and
     domain variants of one ability belong to one family.
  2. Across runs, an ability that timed out at least ``timeouts_to_block`` times and never succeeded is not offered.
     The record is kept in a JSON file (runs/caldera/ability_outcomes.json).
  3. Domain abilities (AD, PowerView, Domain in the name) are not offered unless the lab is a domain
     (CALDERA_LAB_IS_DOMAIN=1). The lab used so far is a standalone machine.

A result counts as a success only when the status is 0 AND the output is not empty AND the output does not show a
known failure text. Status 0 with an empty or error output was counted as success before, and that led the planner
to stop with a false claim of success.
"""
import json
import os
import re
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

from red.caldera.mission import _AV_BLOCK_PHRASES
from red.caldera.scope import plain_command

OK_STATUS = '0'
TIMEOUT_STATUS = '124'
TIMEOUT_STATUSES = frozenset({'124', 'timeout'})


def is_timeout_status(status):
    """True for both Caldera's kill code ('124') and client.wait()'s poll timeout ('timeout')."""
    return str(status).strip().lower() in TIMEOUT_STATUSES


# Words that say where or how an ability runs, not what it does. They are ignored when two names are compared.
_SCOPE_WORDS = frozenset({'windows', 'powershell', 'cmd', 'local', 'domain', 'basic', 'via', 'wmic', 'all', 'on',
                          'the', 'a', 'with', 'using', 'sh', 'psh', 'ps', 'command', 'prompt', 'and', 'of', 'in'})

ACCESS_DENIED_MARKERS = (
    'access is denied',
    'requires elevation',
    'permission denied',
    'unauthorizedaccess',
)

# Output text that means the command failed even when the status is 0 (shares AV & access-denied markers).
FAILURE_MARKERS = (
    'is not recognized',
    'Invalid command',
    'cannot find the path',
    'The system cannot find the file specified',
    'The system cannot find the path specified',
    'Cannot find path',
    'Encountered an error starting the process',
    'This command cannot be run due to the error',
    'The hash literal was incomplete',
    'Unknown command',
    'not recognized as',
    'Exception calling',
    'Unable to connect to the remote server',
    'Failed with hr',
    'CmdTool: Failed',
) + _AV_BLOCK_PHRASES + ACCESS_DENIED_MARKERS

# Output patterns indicating the command ran to exit 0 but yielded zero useful results (false success).
ZERO_RESULT_PATTERNS = (
    re.compile(r'\b0\s+open\s+ports?\b', re.I),
    re.compile(r'\b0\s+ports?\s+tested\b', re.I),
    re.compile(r'\bno\s+credentials?\b', re.I),
    re.compile(
        r'\b(?:0|zero)\s+(?:credentials?|hashes?|hosts?|shares?|accounts?|entries|results?)\s+'
        r'(?:found|dumped|recovered|listed|tested|reachable)\b',
        re.I,
    ),
)

TACTIC_ZERO_RESULT_PATTERNS = {
    'discovery': (
        re.compile(
            r'\b0\s+(?:open\s+)?(?:ports?|hosts?|shares?|services?|processes|files?|items?|entries)\s+'
            r'(?:found|tested|discovered|listed|open|running|reachable)\b',
            re.I,
        ),
        re.compile(r'\bno\s+(?:open\s+ports?|shares?|hosts?|results?|matching)\b', re.I),
        re.compile(r'\bnothing\s+found\b', re.I),
    ),
    'credential-access': (
        re.compile(r'\bno\s+saved\s+credentials?\b', re.I),
        re.compile(r'\b0\s+credentials?\b', re.I),
        re.compile(r'\bnone\s+stored\b', re.I),
        re.compile(r'\bvault\s+is\s+empty\b', re.I),
        re.compile(r'\bnothing\s+found\b', re.I),
    ),
}

_STDERR_SPLIT_RE = re.compile(r'(?:^|\s)\[stderr\]\s*', re.I)
_STDERR_BENIGN_LINE_RE = re.compile(r'^\s*(?:WARNING|VERBOSE|DEBUG|INFO)\s*:', re.I)
_STDERR_ERROR_RE = re.compile(
    r'(?:^|\n)\s*[A-Za-z][\w.-]*\s+:\s*'   # PowerShell cmdlet error format ("Get-content : ...")
    r'|\bat\s+line:\d+'
    r'|\bcategoryinfo\b'
    r'|\bfullyqualifiederrorid\b'
    r'|\b(?:error|failed|exception|cannot|denied|invalid|not recognized|not found|blocked|malicious|unable to|incomplete)\b',
    re.I,
)

# Command execution patterns blocked as a family when Windows Defender / AMSI triggers blocked_by_av.
_IEX_RE = re.compile(r'\b(?:iex|invoke-expression)\b', re.I)
_DOWNLOAD_CRADLE_RE = re.compile(
    r'\b(?:iwr|irm|invoke-webrequest|invoke-restmethod|downloadstring|downloadfile|webclient)\b|https?://',
    re.I,
)
_WEBCLIENT_DL_RE = re.compile(
    r'new-object\s+(?:system\.)?net\.webclient.*download(?:string|file)',
    re.I | re.S,
)


@dataclass(frozen=True)
class AbilityRule:
    """Per-ability semantic verification policy."""
    required_keywords: Tuple[str, ...] = ()
    allow_silent: bool = False
    verify_hint: str = ''
    verify_command_terms: Tuple[str, ...] = ()
    verify_expected_keywords: Tuple[str, ...] = ()


@dataclass(frozen=True)
class OutcomeEvaluation:
    """Detailed result of evaluating a finished link's status + output."""
    ok: bool
    state: str                   # 'ok' | 'fail' | 'unverified_silent'
    reason: str
    needs_verification: bool = False
    verify_hint: str = ''


# Known Caldera ability-specific verification rules (by ability_id).
ABILITY_VERIFICATION_RULES: Dict[str, AbilityRule] = {
    # Enumerate Windows Defender exclusion paths via MpCmdRun.exe (T1518.001)
    'c9468d23417e2c44e58b0b52207982bd': AbilityRule(
        required_keywords=('skipped', 'excluded', 'exclusion', 'no threats'),
    ),
    # Enumerate credentials from Windows Credential Manager using vaultcmd.exe (T1555)
    '6bbb6f8b1db42e2c2c79892e8c31feb3': AbilityRule(
        required_keywords=('resource:', 'identity:', 'target:', 'package sid:', 'type:'),
    ),
    # Network Share Discovery PowerShell (T1135 - get-smbshare)
    '07b8feaeff9b3b5f4b7cc0cedd01fe9a': AbilityRule(
        required_keywords=('name', 'scopename', 'admin$', 'ipc$', 'c$'),
    ),
    # Change Powershell Execution Policy to Bypass (T1112 - Set-ExecutionPolicy is silent on exit 0)
    '0424ccb447bfa66b94162266f55ecd52': AbilityRule(
        allow_silent=True,
        verify_hint='Get-ExecutionPolicy -List',
        verify_command_terms=('get-executionpolicy',),
        verify_expected_keywords=('bypass',),
    ),
}

# PowerShell cmdlets that genuinely exit 0 with empty stdout on Windows -> need read-only verification.
_SILENT_COMMAND_SPECS = (
    (
        re.compile(r'\bSet-ExecutionPolicy\b', re.I),
        'Get-ExecutionPolicy -List',
        ('get-executionpolicy',),
        re.compile(r'-ExecutionPolicy\s+([A-Za-z]+)', re.I),
    ),
    (
        re.compile(r'\b(?:Set|New|Remove)-ItemProperty\b', re.I),
        'Get-ItemProperty',
        ('get-itemproperty',),
        None,
    ),
)

_DOMAIN_NAME = re.compile(r'\bdomain\b|active directory|powerview|adfind|get-ad|\bLDAP\b', re.I)


def _split_stdout_stderr(text: str) -> Tuple[str, str]:
    parts = _STDERR_SPLIT_RE.split(text or '', maxsplit=1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    return (text or '').strip(), ''


def _stderr_indicates_failure(stdout: str, stderr: str) -> bool:
    if not stderr:
        return False
    # Ignore benign PowerShell CLIXML progress streams unless they contain an Error element
    if stderr.startswith('#< CLIXML') and 'S="Error"' not in stderr and 'S="error"' not in stderr:
        return False
    if not stdout:
        return True
    non_log_lines = [ln for ln in stderr.splitlines() if not _STDERR_BENIGN_LINE_RE.match(ln)]
    if not non_log_lines:
        return False
    return bool(_STDERR_ERROR_RE.search('\n'.join(non_log_lines)))


def silent_verify_spec(
    command: str = '',
    ability_name: str = '',
    ability_id: str = '',
    ability_rules: Optional[Dict[str, AbilityRule]] = None,
) -> Optional[Tuple[str, Tuple[str, ...], Tuple[str, ...]]]:
    """If the ability/command is normally silent on success, return (verify_hint, command_terms, expected_keywords)."""
    rules = ability_rules if ability_rules is not None else ABILITY_VERIFICATION_RULES
    rule = rules.get(ability_id) if ability_id else None
    cmd_text = plain_command(command or '')
    if rule is not None and rule.allow_silent:
        expected = list(rule.verify_expected_keywords)
        if not expected and cmd_text:
            m = re.search(r'-ExecutionPolicy\s+([A-Za-z]+)', cmd_text, re.I)
            if m:
                expected.append(m.group(1).lower())
        return (
            rule.verify_hint or 'verify target state',
            rule.verify_command_terms,
            tuple(expected),
        )
    for pat, hint, cmd_terms, arg_re in _SILENT_COMMAND_SPECS:
        if cmd_text and pat.search(cmd_text):
            expected = ()
            if arg_re is not None:
                m = arg_re.search(cmd_text)
                if m:
                    expected = (m.group(1).lower(),)
            return hint, cmd_terms, expected
    return None


def command_families(command: str) -> frozenset:
    """Detect AV-flagged execution-pattern families (IEX download cradles) to suppress sibling payloads."""
    out = set()
    for text in {command or '', plain_command(command or '')}:
        if not text:
            continue
        if (_IEX_RE.search(text) and _DOWNLOAD_CRADLE_RE.search(text)) or _WEBCLIENT_DL_RE.search(text):
            out.add('cmd_family:iex_download_cradle')
    return frozenset(out)


def evaluate_outcome(
    status,
    output,
    *,
    ability_id: str = '',
    ability_name: str = '',
    tactic: str = '',
    command: str = '',
    required_keywords: Sequence[str] = (),
    ability_rules: Optional[Dict[str, AbilityRule]] = None,
) -> OutcomeEvaluation:
    """Evaluate a finished link's status + stdout/stderr against generic, tactic, and per-ability rules."""
    if is_timeout_status(status):
        return OutcomeEvaluation(False, 'fail', f'timeout (status={status})')
    if str(status) != OK_STATUS:
        return OutcomeEvaluation(False, 'fail', f'nonzero_status ({status})')

    text = (output or '').strip()
    if not text:
        spec = silent_verify_spec(command, ability_name, ability_id, ability_rules=ability_rules)
        if spec is not None:
            return OutcomeEvaluation(
                ok=False,
                state='unverified_silent',
                reason='empty_output_needs_verification',
                needs_verification=True,
                verify_hint=spec[0],
            )
        return OutcomeEvaluation(False, 'fail', 'empty_output')

    stdout, stderr = _split_stdout_stderr(text)
    if _stderr_indicates_failure(stdout, stderr):
        return OutcomeEvaluation(False, 'fail', 'stderr_error')

    low = text.lower()
    if any(marker.lower() in low for marker in FAILURE_MARKERS):
        return OutcomeEvaluation(False, 'fail', 'failure_marker_in_output')

    if any(pat.search(text) for pat in ZERO_RESULT_PATTERNS):
        return OutcomeEvaluation(False, 'fail', 'zero_result_output')

    tactic_low = (tactic or '').strip().lower()
    for pat in TACTIC_ZERO_RESULT_PATTERNS.get(tactic_low, ()):
        if pat.search(text):
            return OutcomeEvaluation(False, 'fail', 'zero_result_output')

    rules = ability_rules if ability_rules is not None else ABILITY_VERIFICATION_RULES
    rule = rules.get(ability_id) if ability_id else None
    if rule is not None and rule.required_keywords:
        target_text = (stdout or text).lower()
        if not any(kw.lower() in target_text for kw in rule.required_keywords):
            return OutcomeEvaluation(False, 'fail', 'missing_ability_keyword')

    if required_keywords:
        target_text = (stdout or text).lower()
        if not any(kw.lower() in target_text for kw in required_keywords):
            return OutcomeEvaluation(False, 'fail', 'postcondition_missing_evidence_keyword')

    return OutcomeEvaluation(True, 'ok', 'ok')


def outcome_ok(
    status,
    output,
    *,
    ability_id: str = '',
    ability_name: str = '',
    tactic: str = '',
    command: str = '',
    required_keywords: Sequence[str] = (),
    ability_rules: Optional[Dict[str, AbilityRule]] = None,
) -> bool:
    """True when a finished link really succeeded: status 0, clean stdout/stderr, non-zero evidence, no failure text."""
    return evaluate_outcome(
        status,
        output,
        ability_id=ability_id,
        ability_name=ability_name,
        tactic=tactic,
        command=command,
        required_keywords=required_keywords,
        ability_rules=ability_rules,
    ).ok


def family_key(name, fallback=''):
    """The family of an ability name: its significant words, sorted. Text in brackets and scope words are ignored."""
    text = re.sub(r'\([^)]*\)', ' ', (name or '').lower())
    words = sorted({w for w in re.findall(r'[a-z0-9]+', text) if w not in _SCOPE_WORDS})
    return ' '.join(words) or fallback


def is_domain_ability(name):
    return bool(_DOMAIN_NAME.search(name or ''))


class AbilityMemory:
    """Outcome counts per ability id. Thread-safe. Pass ``path`` to keep the counts across runs."""

    def __init__(self, path=None, timeouts_to_block=2, allow_domain=False, ability_rules=None):
        self.path = Path(path) if path else None
        self.timeouts_to_block = timeouts_to_block
        self.allow_domain = bool(allow_domain)
        self.ability_rules = dict(ABILITY_VERIFICATION_RULES)
        if ability_rules:
            self.ability_rules.update(ability_rules)
        self._lock = threading.Lock()
        self._data = self._load()

    def _load(self):
        if self.path is None or not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding='utf-8'))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save(self):
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), suffix='.tmp')
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            json.dump(self._data, fh, indent=2, ensure_ascii=False)
        os.replace(tmp, self.path)

    def record(
        self,
        ability_id,
        name,
        status,
        output,
        *,
        tactic: str = '',
        command: str = '',
        required_keywords: Sequence[str] = (),
        force_ok: Optional[bool] = None,
    ):
        """Count one finished link. Returns True when the link counted as a verified success."""
        if force_ok is not None:
            ok = bool(force_ok)
            unverified_silent = False
        else:
            ev = evaluate_outcome(
                status,
                output,
                ability_id=ability_id,
                ability_name=name,
                tactic=tactic,
                command=command,
                required_keywords=required_keywords,
                ability_rules=self.ability_rules,
            )
            ok = ev.ok
            unverified_silent = (ev.state == 'unverified_silent')
        with self._lock:
            entry = self._data.setdefault(ability_id, {'name': name, 'ok': 0, 'timeouts': 0, 'errors': 0})
            if unverified_silent:
                entry['unverified'] = int(entry.get('unverified', 0)) + 1
            elif ok:
                entry['ok'] += 1
            elif is_timeout_status(status):
                entry['timeouts'] += 1
            else:
                entry['errors'] += 1
            entry['name'] = name
            self._save()
        return ok

    def stats(self, ability_id):
        """Return (ok_count, fail_count) accumulated across runs for ``ability_id``."""
        with self._lock:
            entry = self._data.get(ability_id)
        if not isinstance(entry, dict):
            return 0, 0
        ok = int(entry.get('ok', 0))
        fail = int(entry.get('timeouts', 0)) + int(entry.get('errors', 0))
        return ok, fail

    def all_stats(self):
        """Snapshot {ability_id: (ok_count, fail_count)} across all persisted abilities."""
        with self._lock:
            items = list(self._data.items())
        out = {}
        for aid, entry in items:
            if isinstance(entry, dict):
                out[aid] = (int(entry.get('ok', 0)), int(entry.get('timeouts', 0)) + int(entry.get('errors', 0)))
        return out

    def blocked_across_runs(self, ability_id):
        with self._lock:
            entry = self._data.get(ability_id)
        return bool(entry) and entry.get('ok', 0) == 0 and entry.get('timeouts', 0) >= self.timeouts_to_block

    def blocked_reason(self, link, run_families):
        """Why this link must not be offered now, or None. ``run_families`` is the set of families blocked in this run."""
        if self.blocked_across_runs(link.ability_id):
            return 'timed out in earlier runs'
        key = family_key(link.name, fallback=link.ability_id)
        if key in run_families:
            return 'same family failed in this run'
        for cmd_fam in sorted(command_families(getattr(link, 'command', ''))):
            if cmd_fam in run_families:
                return f'command pattern {cmd_fam} blocked in this run'
        if not self.allow_domain and is_domain_ability(link.name):
            return 'domain ability; the lab is not a domain'
        return None

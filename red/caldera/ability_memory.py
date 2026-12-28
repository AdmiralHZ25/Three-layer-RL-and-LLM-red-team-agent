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
from pathlib import Path

OK_STATUS = '0'
TIMEOUT_STATUS = '124'
TIMEOUT_STATUSES = frozenset({'124', 'timeout'})


def is_timeout_status(status):
    """True for both Caldera's kill code ('124') and client.wait()'s poll timeout ('timeout')."""
    return str(status).strip().lower() in TIMEOUT_STATUSES

# Words that say where or how an ability runs, not what it does. They are ignored when two names are compared.
_SCOPE_WORDS = frozenset({'windows', 'powershell', 'cmd', 'local', 'domain', 'basic', 'via', 'wmic', 'all', 'on',
                          'the', 'a', 'with', 'using', 'sh', 'psh', 'ps', 'command', 'prompt', 'and', 'of', 'in'})

# Output text that means the command failed even when the status is 0.
FAILURE_MARKERS = ('is not recognized', 'Access is denied', 'Invalid command', 'cannot find the path',
                   'Encountered an error starting the process', 'Unknown command', 'not recognized as',
                   'Exception calling', 'Unable to connect to the remote server')

_DOMAIN_NAME = re.compile(r'\bdomain\b|active directory|powerview|adfind|get-ad|\bLDAP\b', re.I)


def outcome_ok(status, output):
    """True when a finished link really did something: status 0, a non-empty output, and no failure text."""
    if str(status) != OK_STATUS:
        return False
    text = (output or '').strip()
    if not text:
        return False
    return not any(marker.lower() in text.lower() for marker in FAILURE_MARKERS)


def family_key(name, fallback=''):
    """The family of an ability name: its significant words, sorted. Text in brackets and scope words are ignored."""
    text = re.sub(r'\([^)]*\)', ' ', (name or '').lower())
    words = sorted({w for w in re.findall(r'[a-z0-9]+', text) if w not in _SCOPE_WORDS})
    return ' '.join(words) or fallback


def is_domain_ability(name):
    return bool(_DOMAIN_NAME.search(name or ''))


class AbilityMemory:
    """Outcome counts per ability id. Thread-safe. Pass ``path`` to keep the counts across runs."""

    def __init__(self, path=None, timeouts_to_block=2, allow_domain=False):
        self.path = Path(path) if path else None
        self.timeouts_to_block = timeouts_to_block
        self.allow_domain = bool(allow_domain)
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

    def record(self, ability_id, name, status, output):
        """Count one finished link. Returns True when the link counted as a success."""
        ok = outcome_ok(status, output)
        with self._lock:
            entry = self._data.setdefault(ability_id, {'name': name, 'ok': 0, 'timeouts': 0, 'errors': 0})
            if ok:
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
        if not self.allow_domain and is_domain_ability(link.name):
            return 'domain ability; the lab is not a domain'
        return None

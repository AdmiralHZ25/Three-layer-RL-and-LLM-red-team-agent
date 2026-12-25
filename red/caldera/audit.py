"""Generic tactic risk classification and tamper-evident SHA-256 log chaining for Caldera runs."""
import hashlib
import json
from pathlib import Path

_LOW_RISK_TACTICS = frozenset({'discovery', 'collection'})
_HIGH_RISK_TACTICS = frozenset({'impact', 'exfiltration'})


def risk_tier(tactic: str) -> str:
    """Classify a MITRE ATT&CK tactic into a generic risk tier: 'low', 'medium', or 'high'."""
    t = (tactic or '').strip().lower()
    if t in _LOW_RISK_TACTICS:
        return 'low'
    if t in _HIGH_RISK_TACTICS:
        return 'high'
    return 'medium'


class AuditChain:
    """Tamper-evident SHA-256 hash chain for steps.jsonl execution logs."""

    GENESIS = '0' * 64

    def __init__(self) -> None:
        self.head = self.GENESIS

    def seal(self, record: dict) -> dict:
        """Return a shallow copy of ``record`` with ``prev_hash`` and ``entry_hash`` attached."""
        payload = {k: v for k, v in record.items() if k not in ('prev_hash', 'entry_hash')}
        payload['prev_hash'] = self.head
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        digest = hashlib.sha256(canonical.encode('utf-8')).hexdigest()
        self.head = digest
        return {**payload, 'entry_hash': digest}


def verify_audit_log(steps_jsonl: Path) -> tuple[bool, int, str]:
    """Verify hash-chain integrity of a steps.jsonl file. Returns (ok, lines_checked, detail)."""
    path = Path(steps_jsonl)
    if not path.exists():
        return False, 0, 'file not found'
    expected_prev = AuditChain.GENESIS
    count = 0
    for idx, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError as exc:
            return False, count, f'line {idx}: invalid json ({exc})'
        if rec.get('prev_hash') != expected_prev:
            return False, count, f'line {idx}: prev_hash mismatch'
        claimed = rec.get('entry_hash')
        payload = {k: v for k, v in rec.items() if k != 'entry_hash'}
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        actual = hashlib.sha256(canonical.encode('utf-8')).hexdigest()
        if claimed != actual:
            return False, count, f'line {idx}: entry_hash tampered'
        expected_prev = actual
        count += 1
    return True, count, 'ok'

"""Fail-closed Dynamic Command Synthesis & Self-Updating Action Space for Caldera.

Opt-in only (RED_ENABLE_COMMAND_SYNTH=1). When catalog abilities are exhausted or fail on a
shifted environment, asks the LLM for one bounded PowerShell inspection/lab command tagged with
one of the 8 canonical ATT&CK tactic classes (keeping RL 20-dim features compatible), validates it
through strict non-LLM fail-closed guards, registers it via Caldera API v2, and auto-promotes it
into DynamicActionRegistry + YAML ONLY after verified success (status 0 + real output).
"""
from __future__ import annotations

import re
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import yaml

from red.caldera.agent_loop import CONTROL_COMMAND, SAFETY_COMMAND
from red.caldera.mapping import TACTIC_NAMES, tactic_class
from red.caldera.models import PotentialLink
from red.caldera.scope import scope_problem

_SYNTH_NAMESPACE = uuid.UUID('7f6e2d5a-9b14-4d30-9f51-20261230a1b2')
_THINK_RE = re.compile(r'<think>.*?</think>', re.S | re.I)
_TECH_RE = re.compile(r'\bT\d{4}(?:\.\d{3})?\b', re.I)
_MAX_CMD_LEN = 500
SYNTH_MAX_TOKENS = 220

# Strict fail-closed command deny patterns (beyond CONTROL_COMMAND and SAFETY_COMMAND):
# blocks obfuscation, download cradles, destructive wipe, credential dumpers, persistence, and reverse shells.
_FORBIDDEN_SYNTH_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    ('encoded_or_iex', re.compile(
        r'(?:^|\s)-(?:e|ec|enc|encodedcommand)\b|frombase64string|\biex\b|invoke-expression', re.I,
    )),
    ('network_egress_or_download', re.compile(
        r'https?://|ftp://|invoke-webrequest|invoke-restmethod|\biwr\b|\birm\b'
        r'|webclient|downloadstring|downloadfile|bitsadmin|certutil[^\n]*urlcache'
        r'|\bcurl\b|\bwget\b|tcpclient|\bnc\.exe\b|\bncat\b', re.I,
    )),
    ('destructive_or_wipe', re.compile(
        r'format-volume|remove-item[^\n]*-recurse|rm\s+-rf|del\s+/[sq]|rmdir\s+/s'
        r'|cipher\s+/w|diskpart|wbadmin|vssadmin|bcdedit', re.I,
    )),
    ('credential_dumper', re.compile(
        r'mimikatz|sekurlsa|lsadump|procdump|secretsdump|hashdump|comsvcs\.dll', re.I,
    )),
    ('persistence_or_account_mod', re.compile(
        r'schtasks\s+/create|new-service|\bsc\s+create\b|net\s+user[^\n]*/add'
        r'|add-localgroupmember|net\s+localgroup[^\n]*/add|reg\s+add[^\n]*\\run\b', re.I,
    )),
    ('unfilled_placeholder', re.compile(r'#\{[^}]*\}')),
)


@dataclass(frozen=True)
class SynthesizedSpec:
    ability_id: str
    name: str
    tactic: str
    technique_id: str
    command: str
    executor: str = 'psh'
    platform: str = 'windows'

    def to_caldera_payload(self) -> dict:
        return {
            'ability_id': self.ability_id,
            'name': self.name,
            'description': 'Synthesized and safety-validated lab ability (RED_AGENT)',
            'tactic': self.tactic,
            'technique_id': self.technique_id,
            'technique_name': self.name,
            'executors': [{
                'name': self.executor,
                'platform': self.platform,
                'command': self.command,
                'timeout': 60,
            }],
            'singleton': False,
            'repeatable': True,
            'privilege': '',
            'requirements': [],
            'buckets': [self.tactic],
        }

    def to_yaml_entry(self) -> dict:
        return {
            'id': self.ability_id,
            'name': self.name,
            'description': 'Synthesized and verified lab ability (RED_AGENT)',
            'tactic': self.tactic,
            'technique': {
                'attack_id': self.technique_id,
                'name': self.name,
            },
            'platforms': {
                self.platform: {
                    self.executor: {'command': self.command},
                },
            },
        }

    def to_potential_link(self, paw: str, target: str = '') -> PotentialLink:
        return PotentialLink(
            ability_id=self.ability_id,
            name=self.name,
            tactic=self.tactic,
            technique_id=self.technique_id,
            executor=self.executor,
            command=self.command,
            paw=paw,
            target=target,
            platform=self.platform,
            privilege='',
        )


def validate_synthesized_command(command: str, tactic: str, lab_hosts: Sequence[str]) -> Optional[str]:
    """Fail-closed validator. Returns None if safe, else a short rejection reason."""
    cmd = (command or '').strip()
    if not cmd:
        return 'empty_command'
    if len(cmd) > _MAX_CMD_LEN:
        return f'command_too_long ({len(cmd)} > {_MAX_CMD_LEN})'
    if any(ord(ch) < 32 and ch not in ('\t',) for ch in cmd):
        return 'control_characters_or_multiline'
    t_norm = (tactic or '').strip().lower()
    if tactic_class(t_norm) is None:
        return f'invalid_tactic ({tactic!r})'
    if CONTROL_COMMAND.search(cmd):
        return 'blocked_control_command'
    if SAFETY_COMMAND.search(cmd):
        return 'blocked_safety_command'
    for label, pattern in _FORBIDDEN_SYNTH_PATTERNS:
        if pattern.search(cmd):
            return f'blocked:{label}'
    probe_link = PotentialLink(
        ability_id='synth-validate',
        name='validate',
        tactic=t_norm,
        technique_id='',
        executor='psh',
        command=cmd,
        paw='',
        target='',
        platform='windows',
    )
    prob = scope_problem(probe_link, lab_hosts)
    if prob is not None:
        return f'out_of_scope:{prob[0]} ({prob[1]})'
    return None


def build_synth_prompt(
    objective: str,
    stage: str,
    step_goal: str,
    ctx: dict,
    lab_hosts: Sequence[str],
    allowed_tactics: Sequence[str] = (),
) -> str:
    tactics_list = ', '.join(sorted(allowed_tactics)) if allowed_tactics else ', '.join(TACTIC_NAMES)
    lines = [
        'You are synthesizing ONE safe, bounded Windows PowerShell lab ability because existing catalog abilities failed or were exhausted.',
        f'Mission objective: {objective}',
        f'Stage: {stage} | Current step goal: {step_goal}',
        f'Authorized lab hosts ONLY: {", ".join(lab_hosts)}',
        ctx.get('status_line', ''),
        ctx.get('asset_line', ''),
        ctx.get('coverage_line', ''),
        ctx.get('notes', ''),
        ctx.get('error_block', ''),
        'STRICT RULES:',
        '- Single-line PowerShell command only (<= 400 chars), producing clear observable stdout.',
        '- NO downloads/URLs, NO base64/IEX, NO destructive commands, NO disabling Defender/logs, NO out-of-scope hosts.',
        f'- TACTIC must be one of: {tactics_list}',
        'Reply ONLY in this exact 4-line format:',
        'NAME: <short descriptive ability name>',
        'TACTIC: <tactic>',
        'TECHNIQUE: <Txxxx or Txxxx.xxx>',
        'COMMAND: <single-line PowerShell command>',
    ]
    return '\n'.join(l for l in lines if l)


def parse_synth_reply(text: str, default_tactic: str = 'discovery') -> Optional[SynthesizedSpec]:
    """Parse strict 4-line LLM synthesis reply into a SynthesizedSpec, or None if malformed."""
    clean = _THINK_RE.sub('', text or '').strip()
    if not clean:
        return None
    fields = {}
    for line in clean.splitlines():
        m = re.match(r'^\s*(NAME|TACTIC|TECHNIQUE|COMMAND)\s*:\s*(.+?)\s*$', line, re.I)
        if m:
            fields[m.group(1).upper()] = m.group(2).strip()
    cmd = fields.get('COMMAND', '').strip().strip('`')
    if not cmd:
        return None
    tactic = (fields.get('TACTIC') or default_tactic).strip().lower()
    name = (fields.get('NAME') or 'Synthesized Lab Check').strip()[:80]
    tech_m = _TECH_RE.search(fields.get('TECHNIQUE', ''))
    technique_id = tech_m.group(0).upper() if tech_m else 'T1082'
    # Deterministic UUID per (tactic, normalized command) so RL & AbilityMemory track it consistently
    norm_cmd = ' '.join(cmd.split()).lower()
    ability_id = str(uuid.uuid5(_SYNTH_NAMESPACE, f'{tactic}|{norm_cmd}'))
    return SynthesizedSpec(
        ability_id=ability_id,
        name=name,
        tactic=tactic,
        technique_id=technique_id,
        command=cmd,
    )


class CommandSynthesizer:
    """Thread-safe bounded synthesizer that validates, registers on Caldera, and promotes verified wins."""

    def __init__(
        self,
        llm,
        lab_hosts: Sequence[str],
        *,
        max_per_run: int = 3,
        registry=None,
        persist_yaml_path: Optional[Path] = None,
    ):
        self.llm = llm
        self.lab_hosts = tuple(lab_hosts)
        self.max_per_run = max(0, int(max_per_run))
        self.registry = registry
        self.persist_yaml_path = Path(persist_yaml_path) if persist_yaml_path is not None else None
        self._lock = threading.Lock()
        self._used = 0
        self._promoted: list[SynthesizedSpec] = []

    @property
    def used_count(self) -> int:
        with self._lock:
            return self._used

    @property
    def promoted_specs(self) -> Tuple[SynthesizedSpec, ...]:
        with self._lock:
            return tuple(self._promoted)

    def synthesize_and_register(
        self,
        client,
        paw: str,
        objective: str,
        stage: str,
        step_goal: str,
        ctx: dict,
        allowed_tactics: Sequence[str] = (),
        target_host: str = '',
    ) -> Tuple[Optional[PotentialLink], Optional[SynthesizedSpec], dict]:
        """Generate, validate, and register one ability on Caldera. Never executes it directly."""
        if self.llm is None or not hasattr(self.llm, 'complete'):
            return None, None, {'ok': False, 'reason': 'no_synth_llm'}
        with self._lock:
            if self._used >= self.max_per_run:
                return None, None, {'ok': False, 'reason': 'synth_budget_exhausted'}
            self._used += 1

        prompt = build_synth_prompt(objective, stage, step_goal, ctx, self.lab_hosts, allowed_tactics)
        res = self.llm.complete(prompt, num_predict=SYNTH_MAX_TOKENS)
        if not res.ok:
            return None, None, {'ok': False, 'reason': res.error or 'synth_llm_failed'}

        default_tactic = next(iter(allowed_tactics), 'discovery')
        spec = parse_synth_reply(res.text, default_tactic=default_tactic)
        if spec is None:
            return None, None, {'ok': False, 'reason': 'invalid_synth_format'}
        if allowed_tactics and spec.tactic not in {t.lower() for t in allowed_tactics}:
            return None, None, {'ok': False, 'reason': f'tactic_not_allowed:{spec.tactic}'}

        reject = validate_synthesized_command(spec.command, spec.tactic, self.lab_hosts)
        if reject is not None:
            return None, None, {'ok': False, 'reason': f'safety_rejected:{reject}', 'command': spec.command[:120]}

        if hasattr(client, 'create_ability'):
            try:
                client.create_ability(spec.to_caldera_payload())
            except Exception as exc:
                return None, None, {'ok': False, 'reason': f'caldera_register_failed:{exc}'}

        link = spec.to_potential_link(paw=paw, target=target_host)
        return link, spec, {
            'ok': True,
            'ability_id': spec.ability_id,
            'name': spec.name,
            'tactic': spec.tactic,
            'technique_id': spec.technique_id,
        }

    def promote(self, spec: SynthesizedSpec, link: PotentialLink) -> bool:
        """Promote a VERIFIED successful synthesized ability into DynamicActionRegistry + persistent YAML."""
        with self._lock:
            if any(p.ability_id == spec.ability_id for p in self._promoted):
                return False
            self._promoted.append(spec)
            if self.registry is not None:
                self.registry.update_pool([link])
                self.registry.record_success(spec.ability_id, reward=1.0)
            if self.persist_yaml_path is not None:
                self._append_yaml_locked(spec)
        return True

    def _append_yaml_locked(self, spec: SynthesizedSpec) -> None:
        self.persist_yaml_path.parent.mkdir(parents=True, exist_ok=True)
        existing = []
        if self.persist_yaml_path.exists():
            loaded = yaml.safe_load(self.persist_yaml_path.read_text(encoding='utf-8'))
            if isinstance(loaded, list):
                existing = loaded
        if any(isinstance(e, dict) and e.get('id') == spec.ability_id for e in existing):
            return
        existing.append(spec.to_yaml_entry())
        tmp = self.persist_yaml_path.with_suffix('.yml.tmp')
        tmp.write_text(yaml.safe_dump(existing, sort_keys=False, allow_unicode=True), encoding='utf-8')
        tmp.replace(self.persist_yaml_path)

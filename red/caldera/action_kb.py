"""Auto-Grounded Action-Space Knowledge Base (ActionSpaceKB) for RED_AGENT.

Builds a compact, stage-organized capability summary directly from live Caldera potential-links
(and optionally enriches descriptions from local ability YAML files — zero internet, zero manual
hardcoding). Every ability passes through the exact same safety, scope, privilege, executor, and
AbilityMemory filters that Workers enforce, so the KillChainPlanner only designs steps backed by
real executable abilities on the target Windows VM.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import yaml

from red.caldera.agent_loop import offered_links
from red.caldera.models import PotentialLink
from red.caldera.stage_router import CATEGORY_TACTICS

try:
    _YamlLoader = yaml.CSafeLoader
except AttributeError:
    _YamlLoader = yaml.SafeLoader

STAGE_WHITELISTS = {
    'stage1': CATEGORY_TACTICS['recon'],
    'stage2': CATEGORY_TACTICS['advance'],
    'stage3': CATEGORY_TACTICS['impact'],
}

_TECH_RE = re.compile(r'\bT\d{4}(?:\.\d{3})?\b', re.I)


def extract_technique_ids(text: str) -> Tuple[str, ...]:
    """Extract unique MITRE ATT&CK technique IDs (e.g., 'T1555.004', 'T1491') preserving order."""
    seen = set()
    out = []
    for m in _TECH_RE.finditer(text or ''):
        tid = m.group(0).upper()
        if tid not in seen:
            seen.add(tid)
            out.append(tid)
    return tuple(out)


def load_yaml_descriptions(paths: Sequence[Path]) -> Dict[str, str]:
    """Read local Caldera ability YAML files/directories and map ability_id -> short description."""
    descriptions: Dict[str, str] = {}
    yaml_files: List[Path] = []
    for raw_p in paths or ():
        p = Path(raw_p)
        if not p.exists():
            continue
        if p.is_file() and p.suffix.lower() in ('.yml', '.yaml'):
            yaml_files.append(p)
        elif p.is_dir():
            yaml_files.extend(sorted(p.rglob('*.yml')))
            yaml_files.extend(sorted(p.rglob('*.yaml')))

    for yf in yaml_files:
        try:
            data = yaml.load(yf.read_text(encoding='utf-8'), Loader=_YamlLoader)
        except Exception:
            continue
        entries = data if isinstance(data, list) else ([data] if isinstance(data, dict) else [])
        for ab in entries:
            if not isinstance(ab, dict) or not ab.get('id'):
                continue
            aid = str(ab['id']).strip()
            desc = ' '.join(str(ab.get('description') or '').split())
            if aid and desc and aid not in descriptions:
                descriptions[aid] = desc[:140]
    return descriptions


def sync_yaml_abilities(client, yaml_paths: Sequence[Path], log=print) -> set:
    """Auto-register missing local YAML abilities onto the Caldera server via REST API v2.

    Returns the set of ability_ids present in ``yaml_paths`` (whether already installed or newly
    uploaded) so callers can include them in ``curated_ids`` without any manual upload step.
    """
    all_ids: set = set()
    entries_to_check: List[dict] = []
    for raw_p in yaml_paths or ():
        p = Path(raw_p)
        if not p.exists():
            continue
        try:
            data = yaml.load(p.read_text(encoding='utf-8'), Loader=_YamlLoader)
        except Exception:
            continue
        items = data if isinstance(data, list) else ([data] if isinstance(data, dict) else [])
        for ab in items:
            if isinstance(ab, dict) and ab.get('id'):
                aid = str(ab['id']).strip()
                all_ids.add(aid)
                entries_to_check.append(ab)

    if not entries_to_check or not hasattr(client, 'create_ability'):
        return all_ids

    existing_ids: set = set()
    if hasattr(client, 'list_abilities'):
        try:
            existing_ids = {
                str(a.get('ability_id') or '').strip()
                for a in (client.list_abilities() or [])
                if isinstance(a, dict)
            }
        except Exception:
            existing_ids = set()

    uploaded = 0
    for ab in entries_to_check:
        aid = str(ab['id']).strip()
        if aid in existing_ids:
            continue
        tech = ab.get('technique') or {}
        executors = []
        for plat, exec_map in (ab.get('platforms') or {}).items():
            if not isinstance(exec_map, dict):
                continue
            for exec_name, spec in exec_map.items():
                cmd = (spec or {}).get('command', '') if isinstance(spec, dict) else ''
                if cmd:
                    executors.append({
                        'name': str(exec_name).strip(),
                        'platform': str(plat).strip().lower(),
                        'command': cmd,
                        'timeout': 60,
                    })
        if not executors:
            continue
        payload = {
            'ability_id': aid,
            'name': str(ab.get('name') or aid).strip(),
            'description': str(ab.get('description') or '').strip(),
            'tactic': str(ab.get('tactic') or '').strip().lower(),
            'technique_id': str(tech.get('attack_id') if isinstance(tech, dict) else ab.get('technique_id') or '').strip(),
            'technique_name': str(tech.get('name') if isinstance(tech, dict) else ab.get('name') or '').strip(),
            'executors': executors,
            'singleton': False,
            'repeatable': True,
            'privilege': str(ab.get('privilege') or '').strip(),
            'requirements': [],
            'buckets': [str(ab.get('tactic') or '').strip().lower()],
        }
        try:
            client.create_ability(payload)
            existing_ids.add(aid)
            uploaded += 1
        except Exception as exc:
            log(f'[ability-sync] skipped {aid[:8]} ({payload["name"]}): {exc}')
    if uploaded:
        log(f'[ability-sync] auto-registered {uploaded} local YAML ability(ies) onto Caldera')
    return all_ids


def load_yaml_abilities(
    yaml_paths: Sequence[Path],
    paw: str = 'paw-local',
    target: str = 'DESKTOP-WIN11',
    platform: str = 'windows',
) -> Tuple[List[PotentialLink], Dict[str, str]]:
    """Load local Caldera ability YAML file(s) into PotentialLink objects + description lookup.

    Useful both for offline Knowledge-Base testing against your real YAML files (e.g.
    docs/windows_abilities_redagent.yml & docs/lab_safe_impact_abilities.yml) and for local
    enrichment. One PotentialLink is produced per (ability_id, executor) for the requested platform.
    """
    links: List[PotentialLink] = []
    descriptions: Dict[str, str] = {}
    want_plat = (platform or 'windows').strip().lower()

    for raw_p in yaml_paths or ():
        p = Path(raw_p)
        if not p.exists():
            continue
        data = yaml.load(p.read_text(encoding='utf-8'), Loader=_YamlLoader)
        entries = data if isinstance(data, list) else ([data] if isinstance(data, dict) else [])
        for ab in entries:
            if not isinstance(ab, dict) or not ab.get('id'):
                continue
            aid = str(ab['id']).strip()
            name = str(ab.get('name') or aid).strip()
            tactic = str(ab.get('tactic') or '').strip().lower()
            tech = ab.get('technique')
            tech_id = str(tech.get('attack_id') if isinstance(tech, dict) else ab.get('technique_id') or '').strip()
            desc = ' '.join(str(ab.get('description') or '').split())
            if desc:
                descriptions[aid] = desc[:140]
            privilege = str(ab.get('privilege') or '').strip()

            platforms = ab.get('platforms') or {}
            if isinstance(platforms, dict):
                for pkey, exec_map in platforms.items():
                    pnames = {x.strip().lower() for x in str(pkey).split(',')}
                    if want_plat not in pnames or not isinstance(exec_map, dict):
                        continue
                    for exec_name, spec in exec_map.items():
                        cmd = str((spec or {}).get('command') or '') if isinstance(spec, dict) else ''
                        links.append(PotentialLink(
                            paw=paw,
                            ability_id=aid,
                            executor=str(exec_name).strip(),
                            command=cmd,
                            tactic=tactic,
                            technique_id=tech_id,
                            name=name,
                            target=target,
                            platform=want_plat,
                            privilege=privilege,
                        ))
    return links, descriptions


@dataclass
class TechniqueEntry:
    stage: str
    technique_id: str
    tactics: Tuple[str, ...]
    ability_ids: Tuple[str, ...]
    ability_names: Tuple[str, ...]
    executors: Tuple[str, ...]
    ok_count: int = 0
    fail_count: int = 0
    sample_description: str = ''

    @property
    def reliability(self) -> float:
        total = self.ok_count + self.fail_count
        return 0.5 if total == 0 else self.ok_count / total


@dataclass
class ActionSpaceKB:
    """Grounded, stage-partitioned Knowledge Base of executable Caldera abilities."""
    stages: Dict[str, List[TechniqueEntry]] = field(default_factory=lambda: {'stage1': [], 'stage2': [], 'stage3': []})
    descriptions: Dict[str, str] = field(default_factory=dict)
    total_raw_links: int = 0
    total_eligible_abilities: int = 0
    stage_ability_counts: Dict[str, int] = field(default_factory=lambda: {'stage1': 0, 'stage2': 0, 'stage3': 0})
    filtered_out_count: int = 0
    knowledge_sources: Dict[str, object] = field(default_factory=dict)

    @classmethod
    def from_links(
        cls,
        raw_links: Sequence[PotentialLink],
        state=None,
        curated_ids=None,
        agent_privilege: Optional[str] = None,
        blocked_executors: Sequence[str] = (),
        descriptions: Optional[Dict[str, str]] = None,
        yaml_enrich_paths: Sequence[Path] = (),
    ) -> 'ActionSpaceKB':
        """Build an ActionSpaceKB from live Caldera potential-links using exact Worker filtering."""
        desc_map = dict(descriptions or {})
        if yaml_enrich_paths:
            for k, v in load_yaml_descriptions(yaml_enrich_paths).items():
                desc_map.setdefault(k, v)

        priv_now = agent_privilege
        if state is not None and state.snapshot().get('elevated'):
            priv_now = 'Elevated'

        stages_out: Dict[str, List[TechniqueEntry]] = {}
        stage_counts: Dict[str, int] = {}
        seen_eligible_ids = set()

        for st_name in ('stage1', 'stage2', 'stage3'):
            offered = offered_links(
                raw_links,
                tactic_whitelist=STAGE_WHITELISTS[st_name],
                curated_ids=curated_ids,
                agent_privilege=priv_now,
                blocked_executors=blocked_executors,
            )
            if state is not None:
                eligible = state.filter_eligible_links(offered, path_id='__kb__', step_id=st_name)
            else:
                eligible = offered

            # Deduplicate per ability_id (preferring psh over cmd if both survived)
            by_aid: Dict[str, PotentialLink] = {}
            for lnk in eligible:
                prev = by_aid.get(lnk.ability_id)
                if prev is None or (prev.executor == 'cmd' and lnk.executor != 'cmd'):
                    by_aid[lnk.ability_id] = lnk

            deduped = list(by_aid.values())
            stage_counts[st_name] = len(deduped)
            seen_eligible_ids.update(by_aid.keys())

            grouped: Dict[str, List[PotentialLink]] = defaultdict(list)
            for lnk in deduped:
                tid = (lnk.technique_id or '').strip().upper() or f"({lnk.tactic or 'general'})"
                grouped[tid].append(lnk)

            entries: List[TechniqueEntry] = []
            for tid, items in grouped.items():
                tactics = tuple(sorted({(x.tactic or '').strip().lower() for x in items if x.tactic}))
                execs = tuple(sorted({(x.executor or '').strip().lower() for x in items if x.executor}))
                aids = tuple(x.ability_id for x in items)
                names = tuple(dict.fromkeys((x.name or x.ability_id).strip() for x in items))

                ok_sum = 0
                fail_sum = 0
                if state is not None:
                    for x in items:
                        # Pull combined persistent AbilityMemory + live session stats without double-counting
                        if hasattr(state, 'ability_counts'):
                            ok_c, fail_c = state.ability_counts(x.ability_id)
                            ok_sum += ok_c
                            fail_sum += fail_c
                        else:
                            ok_c, fail_c = state._ability_stats.get(x.ability_id, (0, 0))
                            ok_sum += ok_c
                            fail_sum += fail_c
                            if hasattr(state.ability_memory, 'stats'):
                                m_ok, m_fail = state.ability_memory.stats(x.ability_id)
                                ok_sum += m_ok
                                fail_sum += m_fail

                sample_desc = next((desc_map[x.ability_id] for x in items if x.ability_id in desc_map), '')
                entries.append(TechniqueEntry(
                    stage=st_name,
                    technique_id=tid,
                    tactics=tactics,
                    ability_ids=aids,
                    ability_names=names,
                    executors=execs,
                    ok_count=ok_sum,
                    fail_count=fail_sum,
                    sample_description=sample_desc,
                ))

            # Rank by empirical reliability desc, ability count desc, technique_id asc
            entries.sort(key=lambda e: (-e.reliability, -len(e.ability_ids), e.technique_id))
            stages_out[st_name] = entries

        raw_unique_ids = {l.ability_id for l in raw_links}
        platforms = sorted({(getattr(l, 'platform', '') or '').strip().lower() for l in raw_links if getattr(l, 'platform', '')})
        if platforms == ['cage4']:
            primary_source = 'CybORG CAGE-4 live candidates (red.simulator.cage4.candidates)'
        else:
            primary_source = 'Caldera live API (GET /api/v2/operations/{op_id}/potential-links/{paw})'
        yaml_loaded = [Path(p).name for p in (yaml_enrich_paths or ()) if Path(p).exists()]
        sources = {
            'primary_action_catalog': primary_source,
            'yaml_enrichment_files': yaml_loaded,
            'yaml_descriptions_loaded': len(desc_map),
            'empirical_memory': 'AbilityMemory + EnvironmentStateManager' if state is not None else 'none (stateless build)',
            'stage_tactic_taxonomy': 'red/caldera/stage_router.py (CATEGORY_TACTICS) + MITRE ATT&CK v20 (red/caldera/mapping.py)',
            'internet_required': False,
        }
        return cls(
            stages=stages_out,
            descriptions=desc_map,
            total_raw_links=len(raw_links),
            total_eligible_abilities=len(seen_eligible_ids),
            stage_ability_counts=stage_counts,
            filtered_out_count=max(len(raw_unique_ids) - len(seen_eligible_ids), 0),
            knowledge_sources=sources,
        )

    def describe(self, ability_id: str, max_chars: int = 80) -> str:
        """Return compact description for one ability_id, or empty string if unavailable."""
        text = self.descriptions.get(ability_id, '')
        return text[:max_chars] if text else ''

    def known_techniques(self, stage: Optional[str] = None) -> frozenset:
        """All ATT&CK technique IDs present in this KB (optionally filtered to one stage)."""
        target_stages = (stage,) if stage else ('stage1', 'stage2', 'stage3')
        out = set()
        for st in target_stages:
            for e in self.stages.get(st, ()):
                if _TECH_RE.fullmatch(e.technique_id):
                    out.add(e.technique_id.upper())
        return frozenset(out)

    def to_planner_prompt(self, max_techniques_per_stage: int = 8, max_names_per_tech: int = 2) -> str:
        """Render a compact (~250-400 token) grounded action-space summary for KillChainPlanner."""
        if self.total_eligible_abilities == 0:
            return ''
        stage_labels = {
            'stage1': 'STAGE1 (discovery, collection)',
            'stage2': 'STAGE2 (credential-access, privilege-escalation, execution, defense-evasion, persistence)',
            'stage3': 'STAGE3 (impact, exfiltration)',
        }
        src_primary = self.knowledge_sources.get('primary_action_catalog', 'Caldera live potential-links')
        yaml_files = self.knowledge_sources.get('yaml_enrichment_files') or []
        yaml_note = f" + YAML docs ({', '.join(yaml_files)})" if yaml_files else ''
        lines = [
            f'Available Action Space on Target (Knowledge Source: {src_primary}{yaml_note} — ONLY plan steps supported below):'
        ]
        for st in ('stage1', 'stage2', 'stage3'):
            entries = self.stages.get(st, [])
            count = self.stage_ability_counts.get(st, 0)
            lines.append(f'{stage_labels[st]} [{count} eligible abilities]:')
            if not entries:
                lines.append('  - (none currently eligible on server)')
                continue
            for entry in entries[:max_techniques_per_stage]:
                names_txt = '; '.join(entry.ability_names[:max_names_per_tech])
                if len(entry.ability_names) > max_names_per_tech:
                    names_txt += f' (+{len(entry.ability_names) - max_names_per_tech} more)'
                tags = []
                if entry.executors:
                    tags.append('exec=' + '/'.join(entry.executors))
                if entry.ok_count + entry.fail_count > 0:
                    tags.append(f'hist={entry.ok_count}ok/{entry.fail_count}fail')
                tag_str = f" [{' '.join(tags)}]" if tags else ''
                lines.append(f'  - [{entry.technique_id}] {names_txt}{tag_str}')
            if len(entries) > max_techniques_per_stage:
                lines.append(f'  - ... (+{len(entries) - max_techniques_per_stage} additional techniques available)')
        lines.append(
            'Planner Rule: Ground EVERY step in the techniques above and include its exact [T1xxx] ID '
            '(e.g., [T1555.004]) so Workers match real Caldera abilities directly.'
        )
        return '\n'.join(lines)

    def to_dict(self) -> dict:
        """JSON-serializable snapshot saved to runs/.../action_space_kb.json for thesis auditability."""
        return {
            'schema': 'red-agent-action-kb-v1',
            'knowledge_sources': dict(self.knowledge_sources),
            'total_raw_links': self.total_raw_links,
            'total_eligible_abilities': self.total_eligible_abilities,
            'filtered_out_count': self.filtered_out_count,
            'stage_ability_counts': dict(self.stage_ability_counts),
            'stages': {
                st: [
                    {
                        'technique_id': e.technique_id,
                        'tactics': list(e.tactics),
                        'ability_count': len(e.ability_ids),
                        'ability_ids': list(e.ability_ids),
                        'ability_names': list(e.ability_names),
                        'executors': list(e.executors),
                        'ok_count': e.ok_count,
                        'fail_count': e.fail_count,
                        'reliability': round(e.reliability, 3),
                        'sample_description': e.sample_description,
                    }
                    for e in entries
                ]
                for st, entries in self.stages.items()
            },
        }

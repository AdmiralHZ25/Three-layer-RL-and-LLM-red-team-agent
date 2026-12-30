"""On-demand Micro-Skill Router for Local LLM (Tier 2).

Loads concise, original Markdown guidance cards from ``red/llm/skills/*.md`` and selects at most
``max_skills`` (default 2) cards matching the current stage, Asset Graph facts, step goal, and
recent errors. Keeps prompts focused so on-prem models make higher-accuracy selections without
context bloat. Zero external dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_DEFAULT_SKILLS_DIR = Path(__file__).resolve().parent / 'skills'


@dataclass(frozen=True)
class SkillCard:
    skill_id: str
    stages: Tuple[str, ...]
    triggers: Tuple[str, ...]
    priority: int
    body: str


def _parse_card(path: Path) -> Optional[SkillCard]:
    raw = path.read_text(encoding='utf-8').strip()
    if not raw:
        return None
    if '\n---' in raw:
        header_raw, body = raw.split('\n---', 1)
    else:
        header_raw, body = '', raw
    meta: Dict[str, str] = {}
    for line in header_raw.splitlines():
        if ':' not in line:
            continue
        k, v = line.split(':', 1)
        meta[k.strip().lower()] = v.strip()
    skill_id = meta.get('id') or path.stem
    stages = tuple(s.strip().lower() for s in meta.get('stages', '').split(',') if s.strip())
    triggers = tuple(t.strip().lower() for t in meta.get('triggers', '').split(',') if t.strip())
    try:
        priority = int(meta.get('priority', '10'))
    except ValueError:
        priority = 10
    body_clean = body.strip()
    if not body_clean:
        return None
    return SkillCard(
        skill_id=skill_id,
        stages=stages,
        triggers=triggers,
        priority=priority,
        body=body_clean,
    )


class SkillRouter:
    """Selects up to ``max_skills`` relevant micro-skill cards on demand."""

    def __init__(self, skills_dir: Optional[Path] = None, max_skills: int = 2):
        self.skills_dir = Path(skills_dir) if skills_dir is not None else _DEFAULT_SKILLS_DIR
        self.max_skills = max(1, int(max_skills))
        self.cards: List[SkillCard] = self._load_cards()

    def _load_cards(self) -> List[SkillCard]:
        if not self.skills_dir.exists():
            return []
        loaded: List[SkillCard] = []
        for path in sorted(self.skills_dir.glob('*.md')):
            card = _parse_card(path)
            if card is not None:
                loaded.append(card)
        return loaded

    def select(
        self,
        stage: str,
        step_goal: str = '',
        state_snap: Optional[dict] = None,
        error_text: str = '',
        max_skills: Optional[int] = None,
    ) -> List[SkillCard]:
        """Rank cards by stage match + trigger keyword hits in goal/state/errors; return top K."""
        if not self.cards:
            return []
        cap = self.max_skills if max_skills is None else max(0, int(max_skills))
        if cap == 0:
            return []

        stage_low = (stage or '').strip().lower()
        snap = state_snap or {}
        signal_parts = [step_goal or '', error_text or '']
        if snap.get('av_blocked'):
            signal_parts.append('av_blocked blocked_by_av')
        if snap.get('access_denied_seen') or not snap.get('elevated', False):
            signal_parts.append('access_denied priv')
        if snap.get('timeout_seen'):
            signal_parts.append('timeout')
        if snap.get('cred_gained'):
            signal_parts.append('cred lateral')
        for kind, val in (snap.get('facts') or ()):
            signal_parts.append(f'{kind} {val}')
        haystack = ' '.join(signal_parts).lower()

        scored: List[Tuple[int, int, str, SkillCard]] = []
        for card in self.cards:
            stage_match = (not card.stages) or (stage_low in card.stages)
            if not stage_match:
                continue
            hits = sum(1 for trig in card.triggers if trig in haystack)
            # Require at least one signal hit for cross-stage recovery card so it only injects when relevant
            if card.skill_id == 'error_recovery' and hits == 0:
                continue
            score = hits * 10 + card.priority
            scored.append((-score, -card.priority, card.skill_id, card))

        scored.sort(key=lambda item: (item[0], item[1], item[2]))
        return [item[3] for item in scored[:cap]]

    def format_prompt_block(
        self,
        stage: str,
        step_goal: str = '',
        state_snap: Optional[dict] = None,
        error_text: str = '',
        max_skills: Optional[int] = None,
    ) -> Tuple[str, List[str]]:
        """Return (formatted_prompt_text, selected_skill_ids)."""
        picked = self.select(stage, step_goal=step_goal, state_snap=state_snap,
                             error_text=error_text, max_skills=max_skills)
        if not picked:
            return '', []
        sections = ['Active tactical guidance (Micro-Skills):']
        for card in picked:
            sections.append(card.body)
        return '\n'.join(sections), [c.skill_id for c in picked]

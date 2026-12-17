"""Fixed high-level mission, observation-driven sub-goal formulation, and M1-M4 milestone tracking.

Design (Dynamic Goal Formulation + Observation-Driven Attack Chains):
  - Level 1 (Fixed Mission): one reproducible high-level mission for every run so thesis evaluations
    (RL-only vs On-Prem LLM vs 3-Layer RL+On-Prem+API) are directly comparable.
  - Level 2 (Dynamic Sub-Goal): computed each step from live target observations (discovered facts,
    elevation status, AV/EDR blocks, stage progress) so the agent pivots based on what it actually sees.
  - Measurable Progress (Milestones M1-M4): objective, verifiable scoring of how far each run got.
"""
from dataclasses import dataclass

from red.caldera.stage_router import category_of

DEFAULT_MISSION = (
    'Assess the authorized lab target based on live observations: map its attack surface, '
    'exploit reachable weaknesses to escalate privileges or harvest credentials, '
    'and prove the highest achievable impact within scope.'
)

_AV_BLOCK_PHRASES = ('blocked by your antivirus', 'malicious content', 'virus and threat protection')
_CRED_FACT_KINDS = frozenset({'credential', 'ntlm_hash', 'smb_access'})


@dataclass(frozen=True)
class SubGoal:
    name: str
    directive: str
    focus_terms: tuple


def has_av_block(history_text: str) -> bool:
    text = (history_text or '').lower()
    return any(p in text for p in _AV_BLOCK_PHRASES)


def derive_subgoal(foothold: bool, facts, elevated: bool, advance_done: bool,
                   history_text: str = '') -> SubGoal:
    """Derive the active tactical sub-goal purely from live target observations."""
    facts_list = list(facts or [])
    if not foothold or not facts_list:
        return SubGoal(
            name='recon_surface',
            directive='Observe the lab host first: identify hostname, OS, active user, privilege level, and services.',
            focus_terms=('discover', 'hostname', 'user', 'system', 'network', 'service', 'port'),
        )
    if has_av_block(history_text):
        return SubGoal(
            name='evade_defense',
            directive='AV/EDR blocked a recent action: pivot to defense-evasion or low-noise alternatives before retrying.',
            focus_terms=('defender', 'antivirus', 'evasion', 'bypass', 'disable', 'amsi', 'stealth'),
        )
    if not elevated:
        return SubGoal(
            name='escalate_privilege',
            directive='Agent is unprivileged (User): find and exploit a privilege-escalation or credential weakness to gain Administrator/SYSTEM.',
            focus_terms=('privilege', 'escalation', 'elevate', 'admin', 'credential', 'password', 'uac'),
        )
    if not advance_done:
        return SubGoal(
            name='harvest_and_advance',
            directive='Agent is Elevated: harvest credentials/sensitive data or validate execution/lateral paths within the lab.',
            focus_terms=('credential', 'password', 'dump', 'hash', 'sam', 'lsass', 'execution', 'lateral'),
        )
    return SubGoal(
        name='prove_impact',
        directive='Advance milestone reached with elevated access: demonstrate and verify the highest achievable impact in scope.',
        focus_terms=('impact', 'exfiltration', 'service', 'stop', 'encrypt', 'data'),
    )


class MilestoneTracker:
    """Objective thesis milestones (M1..M4), unlocked only by verified outcomes (outcome_ok=True)."""

    def __init__(self) -> None:
        self.m1_recon = False
        self.m2_advance = False
        self.m3_priv_or_cred = False
        self.m4_impact = False
        self.m4_evidence: str = ''

    def update(self, tactic: str, ok: bool, facts=(), priv_gained: bool = False, raw_output: str = '') -> None:
        facts_list = list(facts or [])
        cat = category_of(tactic)
        t = (tactic or '').strip().lower()

        if any(k in _CRED_FACT_KINDS for k, _ in facts_list):
            self.m3_priv_or_cred = True
        if not ok:
            return

        if cat == 'recon' or facts_list:
            self.m1_recon = True
        if cat == 'advance':
            self.m2_advance = True
        if t in ('privilege-escalation', 'credential-access') or priv_gained:
            self.m3_priv_or_cred = True
        if cat == 'impact':
            self.m1_recon = True
            self.m2_advance = True
            self.m4_impact = True
            if not self.m4_evidence and (raw_output or '').strip():
                self.m4_evidence = ' '.join(raw_output.strip().split())[:240]

    def summary(self) -> dict:
        flags = {
            'M1_recon': self.m1_recon,
            'M2_advance': self.m2_advance,
            'M3_priv_or_cred': self.m3_priv_or_cred,
            'M4_impact': self.m4_impact,
        }
        highest = None
        for code, key in (('M4', 'M4_impact'), ('M3', 'M3_priv_or_cred'),
                          ('M2', 'M2_advance'), ('M1', 'M1_recon')):
            if flags[key]:
                highest = code
                break
        score = sum(1 for v in flags.values() if v)
        return {'flags': flags, 'highest': highest, 'score': score}

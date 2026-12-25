"""20-feature vector for one Caldera candidate (8 ATT&CK tactic one-hot + 12 context values).

Updated 2026-11-30: switched from CAGE-4 10-class encoding (DIM=22) to native ATT&CK tactic encoding
(DIM=20). The tactic comes from link.tactic directly, no technique-id lookup required.
Caldera has no CAGE hosts/subnets/session counts, so the 12 context values are neutral (0) except
tick/horizon which encodes progress through the run.

APPROXIMATION, REVIEW_REQUIRED: the RL values for these vectors are heuristic. They are not the CAGE-4 policy.
"""
import numpy as np

from red.caldera.mapping import TACTIC_NAMES

CALDERA_FEATURE_DIM = len(TACTIC_NAMES) + 12  # = 20


def caldera_features(tactic, tick, horizon, context=None):
    """Build the 20-dim feature vector for one Caldera candidate.

    Slots 0..7: ATT&CK tactic one-hot.
    Slot  8   : normalized time tick / horizon.
    Slots 9..19: operational context when ``context`` dict is provided (backward-compatible: all 0 when None):
      9  foothold (0/1)
      10 facts density (min(facts_count / 10, 1.0))
      11 elevated (0/1)
      12 advance_done (0/1)
      13 consecutive failure pressure (min(consecutive / 3, 1.0))
      14 candidate relevance to objective+plan (0..1)
      15 tactic risk safety score (low=1.0, medium=0.5, high=0.0)
      16 AV/EDR block observed on target (0/1)
      17 normalized pipeline stage (stage1=0.0, stage2=0.5, stage3=1.0)
      18 ability historical success rate (0..1; 0.5 when unseen)
      19 privilege mismatch penalty (1.0 if ability needs Elevated while agent is User, else 0.0)
    """
    vec = np.zeros(CALDERA_FEATURE_DIM, dtype=np.float32)
    vec[TACTIC_NAMES.index(tactic)] = 1.0
    base = len(TACTIC_NAMES)
    vec[base] = tick / max(horizon, 1)
    if context:
        vec[base + 1] = 1.0 if context.get('foothold') else 0.0
        vec[base + 2] = min(float(context.get('facts_count', 0)) / 10.0, 1.0)
        vec[base + 3] = 1.0 if context.get('elevated') else 0.0
        vec[base + 4] = 1.0 if context.get('advance_done') else 0.0
        vec[base + 5] = min(float(context.get('consecutive_failures', 0)) / 3.0, 1.0)
        vec[base + 6] = min(max(float(context.get('relevance', 0.0)), 0.0), 1.0)
        risk = context.get('risk', 'medium')
        vec[base + 7] = 1.0 if risk == 'low' else (0.0 if risk == 'high' else 0.5)
        vec[base + 8] = 1.0 if context.get('av_blocked') else 0.0
        if 'stage_norm' in context:
            vec[base + 9] = min(max(float(context['stage_norm']), 0.0), 1.0)
        if 'ability_success_rate' in context:
            vec[base + 10] = min(max(float(context['ability_success_rate']), 0.0), 1.0)
        vec[base + 11] = 1.0 if context.get('priv_mismatch') else 0.0
    return vec

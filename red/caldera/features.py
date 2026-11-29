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


def caldera_features(tactic, tick, horizon):
    vec = np.zeros(CALDERA_FEATURE_DIM, dtype=np.float32)
    vec[TACTIC_NAMES.index(tactic)] = 1.0          # tactic one-hot
    vec[len(TACTIC_NAMES)] = tick / max(horizon, 1) # time within the run (the first of the 12 values)
    return vec

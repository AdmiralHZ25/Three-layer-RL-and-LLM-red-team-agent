"""Milestone-based stage provider for StagedHybridChooser.

Routes attack stage from milestone flags (foothold, privilege) in the episode
snapshot dict — the simplest working stage provider for CAGE-4.

The five MITRE ATT&CK kill-chain phases collapse to three specialist keys
(matching stage_mask.py STAGE_ACTIONS):
  no foothold               → 'recon'
  foothold, no privilege    → 'advance'
  foothold + privilege      → 'impact'

Usage:
    state_ref = {'state': {}}
    provider  = make_milestone_provider(state_ref)
    chooser   = StagedHybridChooser(specialists, provider, theta, delta)
    # each step: state_ref['state'] = snapshot(env)
    # or use GoalAwareStagedChooser which calls update_state automatically.

Five-stage variant (make_5stage_provider) uses session_count as a proxy to
distinguish lateral-movement (stage 2) from persistence (stage 3).
"""

STAGE_RECON    = 'recon'
STAGE_ADVANCE  = 'advance'   # foothold phase: credential + lateral movement
STAGE_IMPACT   = 'impact'

# Five-stage keys (matches stage_mask.STAGES_5)
STAGE_FOOTHOLD = 'foothold'
STAGE_LATERAL  = 'lateral'
STAGE_PERSIST  = 'persist'


def make_milestone_provider(state_ref: dict):
    """3-stage provider. ``state_ref['state']`` must hold the current snapshot dict.

    Callable signature: (candidates, knowledge, tick) -> stage_key.
    Returns 'recon' / 'advance' / 'impact'.
    """
    def provider(candidates, knowledge=None, tick=None):
        state = state_ref.get('state', {})
        if not state.get('foothold'):
            return STAGE_RECON
        if not state.get('privilege'):
            return STAGE_ADVANCE
        return STAGE_IMPACT
    return provider


def make_5stage_provider(state_ref: dict, lateral_session_threshold: int = 3):
    """5-stage provider. Distinguishes lateral vs persist by session count.

    Stage sequence:
      0 recon    – not restricted, no foothold
      1 foothold – restricted but not yet in operational zone
      2 lateral  – foothold, session_count < threshold (credential + pivot)
      3 persist  – foothold, session_count >= threshold (persist + stealth)
      4 impact   – privilege gained
    """
    def provider(candidates, knowledge=None, tick=None):
        state = state_ref.get('state', {})
        if not state.get('restricted') and not state.get('foothold'):
            return STAGE_RECON
        if not state.get('foothold'):
            return STAGE_FOOTHOLD
        if state.get('privilege'):
            return STAGE_IMPACT
        if state.get('session_count', 0) < lateral_session_threshold:
            return STAGE_LATERAL
        return STAGE_PERSIST
    return provider

"""Regime-B snapshot builder + router-driven stage provider (Task 2, 18 Nov).

``make_snapshot`` copies ONLY allowlisted primitives (spec M2 section 3) from the policy-visible
``Knowledge`` and the candidate list -- never env, action objects, rewards, counters or seeds. Call it
right before ``inner.choose`` (the Chooser seam).

``router_stage_provider`` plugs the Stage Router into ``StagedHybridChooser`` as its ``stage_provider``:
it returns the key of exactly ONE specialist. UNKNOWN / AMBIGUOUS go to the general agent (``GENERAL``).

``experimental_candidate_predicates`` -- EXPERIMENTAL, NOT VALIDATED.
Candidate-availability predicates for the Stage Router. These are heuristics based on which action
classes the simulator makes available (precondition-gated). They are NOT proven sufficient for stage
identification (gate-C not cleared); use only with --stage-predicates and treat results as exploratory.
"""
from .stage_router import BSnapshot, Stage

GENERAL = 'general'   # multi-head DDQN without a stage mask; must be registered in StageSpecialists

SPECIALIST_FOR_STAGE = {
    Stage.RECON: 'recon',
    Stage.INITIAL_ACCESS: 'advance',
    Stage.PRIVILEGE_ESCALATION: 'advance',
    Stage.LATERAL_MOVEMENT: 'advance',
    Stage.IMPACT: 'impact',
}


def make_snapshot(knowledge, candidates, tick=None, horizon=None, cutoff_seq=None):
    """Immutable, deterministic copy (sorted, so equal states give equal snapshots)."""
    return BSnapshot(
        known=tuple(sorted(knowledge.known)),
        ips=tuple(sorted((str(k), str(v)) for k, v in knowledge.ips.items())),
        current_sessions={a: frozenset(s) for a, s in knowledge.current_sessions.items()},
        attempts={k: v for k, v in knowledge.attempts.items() if v},
        candidates=tuple((c[0], type(c[1]).__name__ if c[1] is not None else '', c[3]) for c in candidates),
        tick=tick, horizon=horizon, cutoff_seq=cutoff_seq)


def experimental_candidate_predicates():
    """DEPRECATED — does NOT work in CAGE-4 because all action types are available from tick 0.
    Use ``session_predicates()`` instead. Kept for reference only."""
    _IMPACT_ACTIONS  = frozenset({'Impact', 'DegradeServices'})
    _ADVANCE_ACTIONS = frozenset({'ExploitRemoteService', 'PrivilegeEscalate'})

    def _has(snap, action_set):
        return any(c[1] in action_set for c in snap.candidates)

    return {
        Stage.IMPACT:    lambda snap, agent, scope: _has(snap, _IMPACT_ACTIONS),
        Stage.LATERAL_MOVEMENT: lambda snap, agent, scope: (
            _has(snap, _ADVANCE_ACTIONS) and not _has(snap, _IMPACT_ACTIONS)),
        Stage.RECON:     lambda snap, agent, scope: (
            not _has(snap, _ADVANCE_ACTIONS) and not _has(snap, _IMPACT_ACTIONS)),
    }


def session_predicates():
    """EXPERIMENTAL — gate-C NOT cleared. Stage predicates using attempt history from knowledge.

    Only IMPACT is included. It fires once Impact or DegradeServices appear in ``snap.attempts``
    — meaning the agent has already entered the impact phase (tried those actions at least once).
    After it fires, the chooser routes to the 'impact' specialist; with the general agent registered
    there, the IMPACT mask (Impact/DegradeServices/Sleep only) keeps the agent focused.

    RECON and ADVANCE predicates are intentionally omitted to avoid masking actions needed for
    lateral movement (all action types are available from tick 0 in CAGE-4; candidate-based
    predicates are non-functional — see ``experimental_candidate_predicates``).

    ``pipeline_eval.py`` registers the general checkpoint under the 'impact' key when
    ``--stage-predicates`` is set so the mask actually activates (see ``route_and_mask``).
    """
    _IMPACT_NAMES = frozenset({'Impact', 'DegradeServices'})

    def _impact_tried(snap, agent, scope):
        # snap.attempts keys are (agent, action_name, target); fire once any impact action was tried
        return any(
            isinstance(k, tuple) and len(k) >= 2 and k[1] in _IMPACT_NAMES
            for k in snap.attempts
        )

    return {Stage.IMPACT: _impact_tried}


def router_stage_provider(router, horizon=None):
    """``stage_provider(candidates, knowledge, tick) -> specialist key`` for ``StagedHybridChooser``.

    shortcut: one estimate per agent with an unresolved target scope; agents that disagree -> AMBIGUOUS
    (spec section 5: never the 'highest' stage). Upgrade when per-(agent, target) routing is needed.
    """
    def provider(candidates, knowledge=None, tick=None):
        snap = make_snapshot(knowledge, candidates, tick, horizon)
        agents = sorted({c[0] for c in candidates})
        stages = {router.predict(snap, a, ('UNRESOLVED', '')).stage_t for a in agents}
        stage = stages.pop() if len(stages) == 1 else Stage.AMBIGUOUS
        return SPECIALIST_FOR_STAGE.get(stage, GENERAL)
    return provider

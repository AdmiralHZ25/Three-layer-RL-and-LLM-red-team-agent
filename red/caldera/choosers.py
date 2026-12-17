"""Choosers for one step of a Caldera operation.

Every chooser returns (index or None, info). None means no valid choice. The runner then stops (fail closed) and
never picks a default candidate.

Modes:
  llm     the LLM chooses among all allowed candidates
  rl      the RL main head chooses among candidates that have a CAGE class (gate values are logged only)
  rl+llm  RL when the Confidence Gate passes; otherwise the LLM chooses among all allowed candidates
"""
import json
from pathlib import Path

import numpy as np

from red.agents.confidence import ConfidenceGate
from red.llm import AcceptanceGate

from .executor import build_link_prompt
from .features import caldera_features
from .mapping import tactic_class
from .stage_router import category_of

MODES = ('llm', 'rl', 'rl+llm')


def read_gate_lock(path):
    """(theta, delta) from the gate lock file. The file is read only, never changed here."""
    gate = json.loads(Path(path).read_text(encoding='utf-8'))['gate']
    return float(gate['theta']), float(gate['delta'])


class LlmChooser:
    def __init__(self, llm, acceptance=None):
        self.llm = llm
        self.acceptance = acceptance or AcceptanceGate()

    def choose(self, links, stage=None, tick=0, horizon=1, history=None):
        res = self.llm.complete(build_link_prompt(links, stage, history))
        info = {'source': 'LLM', 'llm_ok': res.ok, 'llm_error': res.error, 'latency_s': res.latency_s}
        if not res.ok:
            info['source'] = 'llm_failed'
            return None, info
        verdict = self.acceptance.accept(res.text, len(links))
        if verdict['accepted']:
            return verdict['index'], info
        info['source'] = 'llm_rejected'
        info['reason'] = verdict['reason']
        return None, info


class RlChooser:
    def __init__(self, agent, theta, delta):
        self.agent = agent
        self.gate = ConfidenceGate(theta, delta)

    def choose(self, links, stage=None, tick=0, horizon=1, history=None):
        # history is accepted so that every chooser has one signature; RL uses numeric features, not text.
        eligible = [i for i, l in enumerate(links) if tactic_class(l.tactic)]
        if not eligible:
            return None, {'source': 'rl_no_mapped_candidate'}
        tactics = [tactic_class(links[i].tactic) for i in eligible]
        feats = np.stack([caldera_features(t, tick, horizon) for t in tactics])
        qm = self.agent.q_matrix(feats).detach().cpu().numpy().astype(np.float64)
        d = self.gate.decide(qm, self.agent.cfg.main_head)
        pick = d['action']
        info = {'source': 'RL', 'tactic': tactics[pick], 'tau': d['tau'], 'sigma': d['sigma'],
                'gate_passed': d['passed']}
        return eligible[pick], info

    def vote(self, links, index, tick=0, horizon=1):
        """Acceptance Gate for an LLM action (solution overview, figure 6): at least half of the K heads must rank a
        candidate of the SAME tactic class first (RL decides the tactic, the LLM the exact action+target; Caldera
        features are tactic-level, so per-ability agreement is not meaningful). An unmapped action is refused."""
        eligible = [i for i, l in enumerate(links) if tactic_class(l.tactic)]
        if index not in eligible:
            return {'accepted': False, 'mapped': False, 'votes': 0, 'heads': None}
        tactics = [tactic_class(links[i].tactic) for i in eligible]
        feats = np.stack([caldera_features(t, tick, horizon) for t in tactics])
        qm = self.agent.q_matrix(feats).detach().cpu().numpy().astype(np.float64)
        pos = eligible.index(index)
        heads = qm.shape[1]
        want = tactics[pos]   # tactic-level vote: RL decides the tactic class, the LLM the exact action+target
        votes = sum(tactics[int(qm[:, k].argmax())] == want for k in range(heads))
        return {'accepted': 2 * votes >= heads, 'mapped': True, 'votes': votes, 'heads': heads}


class MultiRlChooser:
    """Multi-RL layer for the Caldera loop: several stage specialists instead of one general agent.

    ``agents`` is a dict stage -> MultiHeadDDQNAgent, e.g. {'general','recon','advance','impact'}.

    The stage comes from the stage router (red/caldera/stage_router.py) and is passed to choose()/vote(). Then only
    the candidates of that category are eligible, and the specialist of that category (or the general agent when
    that specialist is not loaded) scores them. Without a stage (older callers), the specialist with the highest
    main-head Q over all candidates is used (max-Q), as before.
    """

    def __init__(self, agents, theta, delta):
        if not agents:
            raise ValueError('MultiRlChooser needs at least one stage agent')
        self.agents = dict(agents)
        self.gate = ConfidenceGate(theta, delta)

    def _specialist(self, stage):
        """(key, agent) for a category: its own specialist, else the general agent, else (None, None)."""
        if stage in self.agents:
            return stage, self.agents[stage]
        if 'general' in self.agents:
            return 'general', self.agents['general']
        return None, None

    def _route(self, links, tick, horizon, stage=None, contexts=None):
        """Return (routed_stage, agent, eligible_idx, q_matrix, tactics) or (None, None, [], None, [])."""
        def _build_feats(eligible_idx, tactics_list):
            if contexts is None:
                return np.stack([caldera_features(t, tick, horizon) for t in tactics_list])
            return np.stack([caldera_features(t, tick, horizon, context=contexts[i])
                             for i, t in zip(eligible_idx, tactics_list)])

        if stage is not None:
            eligible = [i for i, l in enumerate(links) if tactic_class(l.tactic) and category_of(l.tactic) == stage]
            routed, agent = self._specialist(stage)
            if not eligible or agent is None:
                return None, None, [], None, []
            tactics = [tactic_class(links[i].tactic) for i in eligible]
            feats = _build_feats(eligible, tactics)
            qm = agent.q_matrix(feats).detach().cpu().numpy().astype(np.float64)
            return routed, agent, eligible, qm, tactics
        eligible = [i for i, l in enumerate(links) if tactic_class(l.tactic)]
        if not eligible:
            return None, None, [], None, []
        tactics = [tactic_class(links[i].tactic) for i in eligible]
        feats = _build_feats(eligible, tactics)
        best = None   # (score, stage, agent, qm)
        for key, agent in self.agents.items():
            qm = agent.q_matrix(feats).detach().cpu().numpy().astype(np.float64)
            score = float(qm[:, agent.cfg.main_head].max())
            if best is None or score > best[0]:
                best = (score, key, agent, qm)
        _, key, agent, qm = best
        return key, agent, eligible, qm, tactics

    def choose(self, links, stage=None, tick=0, horizon=1, history=None, contexts=None, rel_delta=0.25):
        # Evaluate RL on tactic+time features (trained CAGE-4 contract; avoids untrained context slots causing
        # spurious head disagreement between identical-tactic abilities). shortlist() already ranks abilities by
        # objective + observation sub-goal relevance within each tactic.
        routed, agent, eligible, qm, tactics = self._route(links, tick, horizon, stage, contexts=None)
        if not eligible:
            return None, {'source': 'rl_no_mapped_candidate', 'stage': stage}
        d = self.gate.decide(qm, agent.cfg.main_head)
        pick = d['action']
        chosen_tactic = tactics[pick]
        # Tactic-level head agreement (same contract as vote(): RL decides the tactic, shortlist/LLM the ability).
        head_picks = qm.argmax(axis=0)
        tau_tactic = float(np.mean([tactics[int(p)] == chosen_tactic for p in head_picks]))
        q_mean = float(np.mean(qm[pick, :]))
        sigma_rel = float(d['sigma'] / max(abs(q_mean), 1.0))
        # Scale-invariant gate: passes when tactic agreement tau >= theta AND either raw sigma <= delta
        # (CAGE-4 scale) or relative spread sigma / |Q_mean| <= rel_delta (handles high-Q specialists like advance).
        gate_passed = bool(tau_tactic >= self.gate.theta and (d['sigma'] <= self.gate.delta or sigma_rel <= rel_delta))
        info = {'source': 'RL', 'stage': routed, 'requested_stage': stage, 'tactic': chosen_tactic,
                'tau': tau_tactic, 'tau_index': d['tau'], 'sigma': d['sigma'],
                'sigma_rel': round(sigma_rel, 4), 'q_mean': round(q_mean, 3),
                'gate_passed': gate_passed}
        return eligible[pick], info

    def vote(self, links, index, tick=0, horizon=1, stage=None, contexts=None):
        """Acceptance Gate using the routed specialist's heads: at least half must rank a candidate of the SAME
        tactic class as ``index`` first (RL decides the tactic, the LLM the exact action+target)."""
        routed, agent, eligible, qm, tactics = self._route(links, tick, horizon, stage, contexts=contexts)
        if not eligible or index not in eligible:
            return {'accepted': False, 'mapped': False, 'votes': 0, 'heads': None, 'stage': routed}
        pos = eligible.index(index)
        heads = qm.shape[1]
        want = tactics[pos]   # tactic-level vote: RL decides the tactic class, the LLM the exact action+target
        votes = sum(tactics[int(qm[:, k].argmax())] == want for k in range(heads))
        return {'accepted': 2 * votes >= heads, 'mapped': True, 'votes': votes, 'heads': heads, 'stage': routed}


class HybridChooser:
    """RL > gate > LLM: the RL pick when the gate passes, otherwise the LLM."""

    def __init__(self, rl, llm):
        self.rl = rl
        self.llm = llm

    def choose(self, links, stage=None, tick=0, horizon=1, history=None):
        rl_idx, rl_info = self.rl.choose(links, stage, tick, horizon)
        if rl_idx is not None and rl_info.get('gate_passed'):
            return rl_idx, {**rl_info, 'route': 'RL'}
        llm_idx, llm_info = self.llm.choose(links, stage, tick, horizon, history=history)
        return llm_idx, {**llm_info, 'route': 'LLM', 'rl_info': rl_info}


def make_chooser(mode, llm=None, agent=None, theta=None, delta=None):
    if mode not in MODES:
        raise ValueError(f'unknown mode {mode!r}; use one of {MODES}')
    if mode == 'llm':
        return LlmChooser(llm)
    rl = RlChooser(agent, theta, delta)
    if mode == 'rl':
        return rl
    return HybridChooser(rl, LlmChooser(llm))

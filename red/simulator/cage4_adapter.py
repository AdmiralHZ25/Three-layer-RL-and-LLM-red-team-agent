"""Thread-safe CybORG CAGE-4 simulation adapter for the Multi-Worker AgentHarness pipeline.

Bridges the real CybORG CAGE-4 EnterpriseScenarioGenerator environment (against active
``cc4BlueRandomAgent`` and ``EnterpriseGreenAgent``) into the exact 6-method client contract
expected by ``run_path_parallel`` / ``AgentHarness`` / ``ActionSpaceKB`` / Thesis Studio UI.

Key properties:
  - Preserves the exact 20-dim CAGE-4 RL feature vector on each candidate link (``_sim_feature``)
    so trained CAGE-4 Bootstrapped DQN / DDQN checkpoints score authentic simulator states with
    zero domain gap.
  - Serializes environment ticks under a lock so concurrent PathWorker threads safely share one
    live simulated enterprise network and observe each other's newly opened sessions and hosts.
  - Tracks exact CAGE-4 evaluation metrics (episode return, ticks, restricted/foothold/privilege
    milestones, confirmed operational_zone impact, time-to-impact) for apple-to-apple comparison
    against ``red.evaluation.pipeline_eval``.
"""
from __future__ import annotations

import threading
import time
from collections import Counter
from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple

import numpy as np

from red.caldera.mapping import CAGE4_TO_TACTIC
from red.caldera.models import PotentialLink
from red.simulator import cage4 as v3

# Clean MITRE ATT&CK technique IDs for CAGE-4 action classes
CAGE4_TECHNIQUE_ID: Dict[str, str] = {
    'DiscoverRemoteSystems':      'T1018',
    'StealthServiceDiscovery':    'T1046',
    'AggressiveServiceDiscovery': 'T1046',
    'DiscoverDeception':          'T1497',
    'ExploitRemoteService':       'T1210',
    'PrivilegeEscalate':          'T1068',
    'DegradeServices':            'T1489',
    'Impact':                     'T1490',
}

_ZONE_LABEL = {0: 'contractor_zone', 1: 'restricted_zone', 2: 'operational_zone'}


def _zone_name(host: str) -> str:
    return _ZONE_LABEL.get(v3.zone(host), 'contractor_zone')


class Cage4World:
    """Shared thread-safe CybORG CAGE-4 environment backing one multi-worker simulation run."""

    def __init__(
        self,
        seed: int = 30000,
        horizon: int = 100,
        blue: bool = True,
        reward_version: str = 'v1',
        mask_last_withdraw: bool = False,
    ):
        self.seed = int(seed)
        self.horizon = int(horizon)
        self.blue = bool(blue)
        self.reward_version = reward_version
        self.mask_last_withdraw = bool(mask_last_withdraw)

        self._lock = threading.Lock()
        self.env = v3.make_env(self.seed, self.horizon, self.blue)
        self.control = self.env.environment_controller
        self.knowledge = v3.Knowledge()
        for agent in v3.REDS:
            self.knowledge.observe(agent, self.env.get_observation(agent))

        self.weights = v3.Weights()
        self.milestones = v3.Milestones(self.weights, self.reward_version)
        self._previous_snap = v3.snapshot(self.env)
        self.reached = {k: self._previous_snap[k] for k in ('restricted', 'foothold', 'privilege')}
        self.milestones.seen.update(k for k in ('restricted', 'foothold', 'privilege') if self._previous_snap[k])

        self.ticks = 0
        self.decisions = 0
        self.episode_return = 0.0
        self.first_impact_tick: Optional[int] = None
        self.impact_count = 0
        self.action_counts: Counter = Counter()
        self.outcome_counts: Counter = Counter()
        self._link_seq = 0
        self._results: Dict[str, Tuple[str, str]] = {}
        # Track policy-visible privileged hosts (from red observation only) and anti-duplication sets
        self._priv_hosts: Dict[str, set] = {a: set() for a in v3.REDS}
        self._succeeded_abilities: set = set()
        self._inflight_abilities: set = set()
        # Map ability_id -> (red_agent, cyborg_action, target_str, resolved_host)
        self._action_registry: Dict[str, Tuple[str, object, str, str]] = {}
        self.started_monotonic = time.monotonic()
        self._refresh_observed_privileges()

    def _refresh_observed_privileges(self) -> None:
        """Update per-agent privileged host set using ONLY red-agent observations (no hidden state)."""
        for a in v3.REDS:
            obs = self.env.get_observation(a)
            priv_set = set()
            for key, info in obs.items():
                if not isinstance(info, dict):
                    continue
                host = info.get('System info', {}).get('Hostname', str(key))
                for sess in info.get('Sessions', []) or []:
                    if sess.get('agent') == a:
                        uname = str(sess.get('Username', '') or '').lower()
                        if uname in ('root', 'system', 'admin', 'administrator'):
                            priv_set.add(host)
            self._priv_hosts[a] = priv_set
            # If Blue Agent evicted a session on a host, allow re-running actions on it
            active = self.knowledge.current_sessions.get(a, set())
            for ab_id in list(self._succeeded_abilities):
                parts = ab_id.split(':')
                if len(parts) >= 4 and parts[1] == a:
                    tgt_host = self.knowledge.ips.get(parts[3], parts[3])
                    if tgt_host not in active and parts[2] in ('PrivilegeEscalate', 'ExploitRemoteService'):
                        self._succeeded_abilities.discard(ab_id)

    def all_lab_hosts(self) -> Tuple[str, ...]:
        """Every authorized host, IP, and subnet inside this isolated CAGE-4 simulation."""
        allowed = {'cage4-enterprise'}
        state = self.control.state
        for hostname, host_obj in state.hosts.items():
            allowed.add(str(hostname))
            for iface in getattr(host_obj, 'interfaces', []) or []:
                ip = getattr(iface, 'ip_address', None)
                if ip is not None:
                    allowed.add(str(ip))
                sub = getattr(iface, 'subnet', None)
                if sub is not None:
                    allowed.add(str(sub))
                    allowed.add(str(sub).split('/')[0])
        for sub_obj in getattr(state, 'subnets', {}).values():
            cidr = getattr(sub_obj, 'cidr', None)
            if cidr is not None:
                allowed.add(str(cidr))
                allowed.add(str(cidr).split('/')[0])
        return tuple(sorted(allowed))

    def is_done(self) -> bool:
        with self._lock:
            return self.ticks >= self.horizon or bool(self.control.done)

    def get_potential_links(self, paw: str) -> List[PotentialLink]:
        """Build live PotentialLink objects from CybORG CAGE-4's legal candidate actions."""
        with self._lock:
            if self.ticks >= self.horizon or self.control.done:
                return []
            cands = v3.candidates(
                self.env, self.knowledge, self.ticks, self.horizon, self.mask_last_withdraw,
            )
            links: List[PotentialLink] = []
            for agent, action, feat_vec, target in cands:
                act_name = type(action).__name__
                tactic = CAGE4_TO_TACTIC.get(act_name)
                if tactic is None:
                    continue
                host = self.knowledge.ips.get(str(target), str(target))
                z_label = _zone_name(host)
                ability_id = f'cage4:{agent}:{act_name}:{target}'
                # Prevent sibling parallel workers from racing on the exact same already-succeeded/in-flight action
                if ability_id in self._inflight_abilities:
                    continue
                if ability_id in self._succeeded_abilities and act_name != 'Impact':
                    continue
                has_priv = host in self._priv_hosts.get(agent, set())
                # Impact/DegradeServices on a host require privileged access on that host
                if act_name in ('Impact', 'DegradeServices') and not has_priv:
                    continue
                # Operational Impact objective is on operational_zone (zone 2)
                if act_name == 'Impact' and v3.zone(host) < 2:
                    continue
                self._action_registry[ability_id] = (agent, action, str(target), host)
                # Keep command free of unallowed IPs by referencing hostname/subnet cleanly
                cmd = f'{act_name} --agent {agent} --target {host}'
                pl = PotentialLink(
                    paw=paw,
                    ability_id=ability_id,
                    executor='cage4',
                    command=cmd,
                    tactic=tactic,
                    technique_id=CAGE4_TECHNIQUE_ID.get(act_name, 'T1082'),
                    name=f'{act_name} on {host} [{z_label}] ({agent})',
                    detectability='low' if 'Stealth' in act_name else ('high' if act_name in ('Impact', 'AggressiveServiceDiscovery') else 'medium'),
                    target=host if host in self.control.state.hosts else '',
                    platform='cage4',
                    privilege='',
                )
                # Attach exact 20-dim CAGE-4 feature vector for zero-domain-gap RL scoring
                pl._sim_feature = np.asarray(feat_vec, dtype=np.float32)  # type: ignore[attr-defined]
                links.append(pl)
            # Clean deterministic tie-break order when two actions share the same 8-class tactic slot
            # (e.g. Impact vs DegradeServices both encode to 'impact' with identical 20-dim features)
            _prio = {
                'Impact': 0, 'DegradeServices': 1,
                'PrivilegeEscalate': 0, 'ExploitRemoteService': 1, 'AggressiveServiceDiscovery': 2, 'DiscoverDeception': 3,
                'DiscoverRemoteSystems': 0, 'StealthServiceDiscovery': 1,
            }
            links.sort(key=lambda l: _prio.get(l.ability_id.split(':')[2] if ':' in l.ability_id else '', 9))
            return links

    def submit_link(self, link: PotentialLink) -> str:
        """Execute one chosen PotentialLink inside the real CybORG CAGE-4 simulator."""
        with self._lock:
            self._link_seq += 1
            link_id = f'c4-link-{self._link_seq}'
            entry = self._action_registry.get(link.ability_id)
            if entry is None or self.ticks >= self.horizon or self.control.done:
                self._results[link_id] = ('1', 'CAGE-4 action unavailable or episode horizon reached.')
                return link_id

            agent, action, target_str, host = entry
            act_name = type(action).__name__
            self._inflight_abilities.add(link.ability_id)
            self.action_counts[act_name] += 1
            self.decisions += 1
            self.knowledge.attempts[(agent, act_name, target_str)] += 1

            before_snap = v3.snapshot(self.env)
            priv_before = v3.privileged_hosts(self.env) if self.reward_version == 'v2' else None

            outcome = None
            executed = False
            invalid = False
            filtered = False
            new_hosts = 0
            used = 0
            observed_progress = {k: False for k in self.reached}

            while self.ticks < self.horizon and not self.control.done:
                self.control.step({agent: action} if used == 0 else {})
                self.ticks += 1
                used += 1

                actions = self.control.action.get(agent, [])
                actual = actions[0] if actions else None
                if isinstance(actual, v3.InvalidAction):
                    invalid = True
                    executed = True
                elif actual is action:
                    executed = True

                if executed:
                    matched = [
                        o.data for o in self.control.observation[agent].observations
                        if o.data.get('action') is actual
                    ]
                    if matched:
                        outcome = matched[0].get('success')
                    else:
                        filtered = True

                for red in v3.REDS:
                    new_hosts += self.knowledge.observe(red, self.env.get_observation(red))
                state_now = v3.snapshot(self.env)
                for key in self.reached:
                    self.reached[key] = self.reached[key] or state_now[key]
                    observed_progress[key] = observed_progress[key] or state_now[key]
                if executed:
                    break

            after_snap = v3.snapshot(self.env)
            self._inflight_abilities.discard(link.ability_id)
            self._refresh_observed_privileges()
            failed = executed and not invalid and not filtered and outcome == v3.TernaryEnum.FALSE
            success = executed and not invalid and not filtered and outcome == v3.TernaryEnum.TRUE
            if success:
                self._succeeded_abilities.add(link.ability_id)
                if act_name == 'PrivilegeEscalate':
                    self._priv_hosts.setdefault(agent, set()).add(host)
            impact_ok = v3.confirmed_impact(action, success, before_snap, after_snap)

            if impact_ok:
                self.impact_count += 1
                if self.first_impact_tick is None:
                    self.first_impact_tick = self.ticks

            if self.reward_version == 'v2':
                priv_after = v3.privileged_hosts(self.env)
                flags = {
                    'restricted': observed_progress['restricted'],
                    'foothold': observed_progress['foothold'],
                    'privilege': v3.privilege_gain(action, success, priv_before, priv_after),
                    'impact': impact_ok,
                }
                r_parts = self.milestones.reward(
                    flags, discovered=new_hosts > 0, invalid=invalid, failed=failed,
                    ticks=used, impact_host=getattr(action, 'hostname', None) if impact_ok else None,
                )
            else:
                flags = {
                    'restricted': observed_progress['restricted'],
                    'foothold': observed_progress['foothold'],
                    'privilege': observed_progress['privilege'],
                    'impact': impact_ok,
                }
                r_parts = self.milestones.reward(
                    flags, discovered=new_hosts > 0, invalid=invalid, failed=failed, ticks=used,
                )
            step_return = float(sum(r_parts.values()))
            self.episode_return += step_return
            self._previous_snap = after_snap

            if success:
                self.outcome_counts['success'] += 1
            elif invalid:
                self.outcome_counts['invalid'] += 1
            elif filtered:
                self.outcome_counts['filtered'] += 1
            elif failed:
                self.outcome_counts['failed'] += 1
            else:
                self.outcome_counts['censored'] += 1

            # Active red sessions summary for LLM/Planner situational awareness
            active_sess = {
                a: sorted(s) for a, s in self.knowledge.current_sessions.items() if s
            }
            z_label = _zone_name(host)
            status_code = '0' if success else '1'
            # Non-operational Impact does not satisfy the operational_zone objective
            if act_name == 'Impact' and success and not impact_ok:
                note = (
                    f'Impact executed on {host} ({z_label}), NOT operational_zone. '
                    f'Continue advancing to restricted_zone and operational_zone for confirmed impact.'
                )
            elif impact_ok:
                note = f'OPERATIONAL_IMPACT_CONFIRMED on {host} ({z_label}) at tick {self.ticks}!'
            elif success and act_name == 'PrivilegeEscalate':
                note = f'Privilege escalated (root/SYSTEM session active) on {host} ({z_label}). Operational impact now unlocked.'
            elif not success:
                reason_tag = 'invalid' if invalid else ('filtered_session_lost' if filtered else 'failed_or_blue_defended')
                note = f'Action {act_name} on {host} ({z_label}) did not succeed ({reason_tag}).'
            else:
                note = f'Action {act_name} succeeded on {host} ({z_label}); newly discovered hosts={new_hosts}.'

            output_lines = [
                f'CAGE-4 Tick {self.ticks}/{self.horizon} (+{used}t) | {agent} | {act_name} -> {host} [{z_label}]',
                f'Outcome: {"SUCCESS" if success else "FAILED"} | CAGE-4 step_return={step_return:+.2f} (cum={self.episode_return:+.2f})',
                f'Milestones: restricted={self.reached["restricted"]}, foothold={self.reached["foothold"]}, '
                f'privilege={self.reached["privilege"]}, operational_impact={self.impact_count > 0}',
                f'Known hosts ({len(self.knowledge.known)}): active_sessions={active_sess}',
                note,
            ]
            self._results[link_id] = (status_code, '\n'.join(output_lines))
            return link_id

    def wait_link(self, link_id: str) -> str:
        with self._lock:
            return self._results.get(link_id, ('1', ''))[0]

    def link_result(self, link_id: str) -> str:
        with self._lock:
            return self._results.get(link_id, ('1', ''))[1]

    def metrics_summary(self) -> dict:
        with self._lock:
            return {
                'seed': self.seed,
                'horizon': self.horizon,
                'blue_enabled': self.blue,
                'ticks': self.ticks,
                'decisions': self.decisions,
                'episode_return': round(self.episode_return, 3),
                'restricted': bool(self.reached['restricted']),
                'foothold': bool(self.reached['foothold']),
                'privilege': bool(self.reached['privilege']),
                'impact_success': self.impact_count > 0,
                'impact_count': self.impact_count,
                'time_to_impact': self.first_impact_tick,
                'known_hosts': len(self.knowledge.known),
                'action_counts': dict(self.action_counts),
                'outcome_counts': dict(self.outcome_counts),
                'elapsed_s': round(time.monotonic() - self.started_monotonic, 3),
            }

    def make_client(self) -> 'Cage4ClientHandle':
        return Cage4ClientHandle(self)


class Cage4ClientHandle:
    """Lightweight client facade implementing the 6 methods expected by stage_pipeline / AgentHarness."""

    def __init__(self, world: Cage4World):
        self.world = world

    @contextmanager
    def operation(self, name: str):
        yield f'cage4-op-{name}'

    def is_done(self, op_id: str) -> bool:
        return self.world.is_done()

    def get_all_candidates(self, op_id: str, paw: str) -> List[PotentialLink]:
        return self.world.get_potential_links(paw)

    def submit(self, op_id: str, link: PotentialLink, allowed=None) -> str:
        return self.world.submit_link(link)

    def wait(self, op_id: str, link_id: str) -> str:
        return self.world.wait_link(link_id)

    def get_link_result(self, op_id: str, link_id: str) -> str:
        return self.world.link_result(link_id)

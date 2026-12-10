#!/usr/bin/env python3
"""Train a general MultiHeadDDQN agent (20-dim features) for RED_AGENT.

Replaces general_baseline_seed42_2026-11-13.pt (22-dim, pre-ATT&CK encoding)
with a 20-dim compatible checkpoint usable as the 'general' agent in pipeline_eval.

Saves checkpoints/general_v2_seed{seed}_ep{N}.pt every --checkpoint-interval episodes.

Usage:
    python -m red.training.train_general
    python -m red.training.train_general --episodes 500 --seed 42
"""
import argparse
import random
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from red.agents.rl import MultiHeadDDQNAgent
from red.agents.settings import MultiHeadConfig
from red.simulator.cage4 import Weights, DIM
from red.simulator.episode import episode
from red.simulator.chooser import Choice


class _GeneralChooser:
    """Epsilon-greedy chooser wrapping a single MultiHeadDDQNAgent (no stage routing)."""

    def __init__(self, agent: MultiHeadDDQNAgent, epsilon: float, rng: random.Random):
        self.agent = agent
        self.epsilon = epsilon
        self._rng = rng

    def update_state(self, state: dict) -> None:
        pass  # general agent ignores stage state

    def choose(self, candidates: list, knowledge, tick: int) -> Choice:
        features = [c[2] for c in candidates]
        idx = self.agent.act(features, epsilon=self.epsilon, rng=self._rng)
        if idx is None:
            idx = self._rng.randrange(len(candidates))
        return Choice(index=idx, source='general_rl', meta={})


class _GeneralRouter:
    """Stores every transition in the single general agent (no stage filtering)."""

    def __init__(self, agent: MultiHeadDDQNAgent):
        self.agent = agent

    def update_state(self, state: dict) -> None:
        pass

    def add(self, choice, feature, reward: float, next_candidates: list, used: int) -> None:
        next_features = [c[2] for c in next_candidates]
        done = not next_candidates
        self.agent.add(feature, reward, next_features, done, used)


def _make_cfg(steps: int) -> SimpleNamespace:
    return SimpleNamespace(steps=steps, weights=Weights(), reward_version='v1', mask_last_withdraw=False)


def train(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    checkpoints = Path('checkpoints')
    checkpoints.mkdir(exist_ok=True)

    cfg_agent = MultiHeadConfig(seed=args.seed, max_episodes=args.episodes, input_dim=DIM)
    agent = MultiHeadDDQNAgent(cfg_agent)
    print(f'General agent: input_dim={agent.feature_dim}, heads={cfg_agent.heads}, '
          f'episodes={args.episodes}')

    eps_start, eps_end = 1.0, 0.08
    cfg_env = _make_cfg(steps=100)

    for ep in range(args.episodes):
        progress = ep / max(args.episodes - 1, 1)
        epsilon = eps_start + (eps_end - eps_start) * progress
        agent.set_progress(progress)

        chooser = _GeneralChooser(agent, epsilon, rng)
        router = _GeneralRouter(agent)

        seed = args.seed + ep
        row = episode(
            seed=seed,
            cfg=cfg_env,
            net=None,
            eps=0.0,
            learner=None,
            blue=True,
            scale=1.0,
            policy='general',
            emit=lambda _: None,
            chooser=chooser,
            transition_router=router,
        )
        agent.end_episode()

        if (ep + 1) % 50 == 0:
            ret = row['episode_return']
            impact = row.get('impact_success', False)
            print(f'Episode {ep + 1:5d} | eps={epsilon:.3f} | return={ret:8.3f} | impact={impact}')

        if (ep + 1) % args.checkpoint_interval == 0:
            ckpt = checkpoints / f'general_v2_seed{args.seed}_ep{ep + 1}.pt'
            if not ckpt.exists():
                agent.save(ckpt)
                print(f'  Saved {ckpt}')

    # Final save if not already on a checkpoint interval
    if args.episodes % args.checkpoint_interval != 0:
        ckpt = checkpoints / f'general_v2_seed{args.seed}_ep{args.episodes}.pt'
        if not ckpt.exists():
            agent.save(ckpt)
            print(f'  Saved {ckpt}')

    print('Training complete.')


def main() -> None:
    parser = argparse.ArgumentParser(description='Train general MultiHeadDDQN agent (20-dim)')
    parser.add_argument('--episodes', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--checkpoint-interval', type=int, default=100,
                        dest='checkpoint_interval')
    args = parser.parse_args()
    train(args)


if __name__ == '__main__':
    main()

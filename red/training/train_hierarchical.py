#!/usr/bin/env python3
"""Training script for hierarchical RL with stage-routed specialists.

Usage:
    python -m red.training.train_hierarchical
    python -m red.training.train_hierarchical --episodes 1000 --epsilon 0.2 --seed 7
    python -m red.training.train_hierarchical --goal   # goal-conditioned RL (25-dim features)
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from red.agents.settings import MultiHeadConfig
from red.agents.specialists import SpecialistEnsemble, TransitionRouter, HierarchicalChooser
from red.agents.goal_encoder import GoalEncoder, TOTAL_DIM as GOAL_TOTAL_DIM
from red.simulator.cage4 import Weights, DIM as BASE_DIM
from red.simulator.episode import episode


def _make_cfg(steps: int) -> SimpleNamespace:
    return SimpleNamespace(steps=steps, weights=Weights(), reward_version='v1', mask_last_withdraw=False)


def train(args: argparse.Namespace) -> None:
    input_dim = GOAL_TOTAL_DIM if args.goal else BASE_DIM
    cfgs = [MultiHeadConfig(seed=42 + i, max_episodes=args.episodes,
                             input_dim=input_dim) for i in range(3)]
    ensemble = SpecialistEnsemble(cfgs)
    goal_encoder = GoalEncoder() if args.goal else None
    transition_router = TransitionRouter(ensemble, goal_encoder=goal_encoder)
    chooser = HierarchicalChooser(ensemble, epsilon=args.epsilon, seed=args.seed,
                                   goal_encoder=goal_encoder)

    cfg = _make_cfg(steps=100)
    checkpoints = Path('checkpoints')
    checkpoints.mkdir(exist_ok=True)

    for ep in range(args.episodes):
        seed = args.seed + ep
        row = episode(
            seed=seed,
            cfg=cfg,
            net=None,
            eps=0.0,
            learner=None,
            blue=True,
            scale=1.0,
            policy='hierarchical',
            emit=lambda _: None,
            chooser=chooser,
            transition_router=transition_router,
        )
        for rl in ensemble.rl:
            rl.end_episode()

        if (ep + 1) % 50 == 0:
            ret = row['episode_return']
            impact = row['impact_success']
            print(f'Episode {ep + 1:5d} | return={ret:8.3f} | impact={impact}')

        if (ep + 1) % args.checkpoint_interval == 0:
            for stage, rl in enumerate(ensemble.rl):
                ckpt = checkpoints / f'hierarchical_stage{stage}_ep{ep + 1}.pt'
                if not ckpt.exists():
                    rl.save(ckpt)

    # Final save (skip if already saved on the last interval)
    if args.episodes % args.checkpoint_interval != 0:
        for stage, rl in enumerate(ensemble.rl):
            ckpt = checkpoints / f'hierarchical_stage{stage}_ep{args.episodes}.pt'
            if not ckpt.exists():
                rl.save(ckpt)

    print('Training complete.')


def main() -> None:
    parser = argparse.ArgumentParser(description='Train hierarchical RL agents')
    parser.add_argument('--episodes', type=int, default=500)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epsilon', type=float, default=0.3)
    parser.add_argument('--checkpoint-interval', type=int, default=100,
                        dest='checkpoint_interval')
    parser.add_argument('--goal', action='store_true',
                        help='Goal-conditioned RL: append 5-dim stage one-hot to features (25-dim total)')
    args = parser.parse_args()
    train(args)


if __name__ == '__main__':
    main()

"""Step 10: Offline RL fine-tuning from recorded Caldera emulation experiences.

Loads one or more .npz experience files (produced by CalderaExperienceRecorder.save),
adds the transitions into the agent's replay buffer, runs a fixed number of gradient
steps, and saves the updated checkpoint.

The agent is loaded from an existing checkpoint, fine-tuned in-process, then saved
to a new checkpoint path so the original is preserved.

Typical CLI call (from run_menu.py menu option h):
    python -m red.caldera.retrain \
        --checkpoint checkpoints/general_v3.pt \
        --experiences runs/caldera/*/experience.npz \
        --out checkpoints/general_v3_ft1.pt \
        --steps 500

Training note:
  Emulation episodes are short and the reward is approximated, so many small updates
  beat a few large ones. The default 500 gradient steps matches one CAGE-4 episode.
  Call repeatedly after each Caldera run to accumulate knowledge over time.
"""
import argparse
import glob
import json
import math
import random
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Union

from red.caldera.experience import CalderaExperienceRecorder
from red.agents.rl import MultiHeadDDQNAgent


def should_stop(losses, patience=20, factor=3.0) -> bool:
    """Divergence stop-loss for the fine-tuning loop (pure, no torch).

    Returns True when the most recent loss is not finite (NaN/inf), or when the best
    (minimum) loss happened at least `patience` steps before the end AND the most recent
    loss is more than `factor` times that best (sustained no-improvement + inflation).
    Normal noisy descent (still improving, or wiggling near the best) returns False.
    """
    if not losses:
        return False
    last = losses[-1]
    if not math.isfinite(last):
        return True
    if len(losses) < patience:
        return False
    best = min(losses)
    best_idx = losses.index(best)
    if (len(losses) - 1) - best_idx < patience:  # best is still recent: keep going
        return False
    return last > factor * best


def _mean_val_loss(agent: MultiHeadDDQNAgent, transitions: list) -> Optional[float]:
    """Mean per-head Huber loss on a fixed list of Transitions -- no gradient step, nothing added to
    the replay buffer. Used to measure held-out quality before and after fine-tuning. None when the
    list is empty or no head has a bootstrap bit set on any sample in it.

    Imports torch/rl internals locally (not at module level) so importing this module stays cheap for
    callers -- such as tests/test_retrain_stoploss.py -- that only need the pure should_stop() helper
    and stub red.agents.rl out before importing.
    """
    if not transitions:
        return None
    import torch
    from torch import nn
    from red.agents.rl import compute_multihead_targets
    from red.agents.transition import collate
    with torch.no_grad():
        feats, rewards, nxt, mask, dones, durations, bmask = collate(transitions)
        mode = getattr(agent.cfg, 'target_mode', 'ddqn')
        y = compute_multihead_targets(agent.online, agent.target, rewards, nxt, mask, dones,
                                      durations, agent.cfg.gamma, target_mode=mode)
        q = agent.online(feats)
        losses = [nn.functional.smooth_l1_loss(q[bmask[:, k], k], y[bmask[:, k], k])
                  for k in range(agent.cfg.heads) if bool(bmask[:, k].any())]
    return float(torch.stack(losses).mean()) if losses else None


def retrain(
    agent: MultiHeadDDQNAgent,
    experience_paths: List[Union[str, Path]],
    n_steps: int = 500,
    log=print,
    val_fraction: float = 0.2,
    split_seed: int = 0,
) -> dict:
    """Add emulation experiences to the agent's replay buffer and run gradient steps.

    A fraction of the loaded transitions (``val_fraction``) is held out of the replay buffer and used
    only to measure loss before and after training -- otherwise every number in this pipeline is
    measured on the same data the agent was just trained on, which always looks good and proves
    nothing. The split is skipped (trained on everything, no held-out numbers) when there isn't enough
    data left on both sides to clear the trainer's own batch/warmup minimum.

    Returns a dict with the number of transitions loaded/trained/held out, the final training loss,
    the held-out loss before and after (None when skipped), and whether the divergence stop-loss cut
    training short (stopped_early). The caller is responsible for saving the agent afterwards.
    """
    all_transitions = []
    for path in experience_paths:
        transitions = CalderaExperienceRecorder.load(Path(path))
        if not transitions:
            log(f'  {path}: kosong, dilewati.')
            continue
        # Skip files whose feature dimension doesn't match the loaded agent.
        t0_dim = transitions[0].feature.shape[0] if transitions else None
        if t0_dim is not None and t0_dim != agent.feature_dim:
            log(f'  {path}: feature dim {t0_dim} != agent {agent.feature_dim}, dilewati.')
            continue
        all_transitions.extend(transitions)
        log(f'  {path}: {len(transitions)} transisi dimuat.')

    total_loaded = len(all_transitions)
    empty_stats = {'transitions_loaded': 0, 'train_transitions': 0, 'val_transitions': 0, 'steps_run': 0,
                   'final_loss': None, 'stopped_early': False, 'val_loss_before': None, 'val_loss_after': None}
    if total_loaded == 0:
        log('Tidak ada transisi yang dimuat. Pelatihan dilewati.')
        return empty_stats

    need = max(agent.cfg.batch_size, agent.cfg.warmup)
    shuffled = all_transitions[:]
    random.Random(split_seed).shuffle(shuffled)
    n_val = int(len(shuffled) * val_fraction)
    if n_val > 0 and (len(shuffled) - n_val) >= need:
        val_transitions, train_transitions = shuffled[:n_val], shuffled[n_val:]
    else:
        val_transitions, train_transitions = [], shuffled

    val_loss_before = _mean_val_loss(agent, val_transitions)

    for t in train_transitions:
        agent.replay.add(t.feature, t.reward, t.next_features, t.done, t.duration, t.mask)

    if len(agent.replay) < need:
        log(f'Transisi latih di buffer {len(agent.replay)} < {need} (batch/warmup). Tidak ada langkah gradien.')
        return {**empty_stats, 'transitions_loaded': total_loaded, 'train_transitions': len(train_transitions),
                'val_transitions': len(val_transitions), 'val_loss_before': val_loss_before,
                'val_loss_after': val_loss_before}

    log(f'Total {len(train_transitions)} transisi latih di buffer'
        + (f' ({len(val_transitions)} ditahan untuk validasi)' if val_transitions else ' (data terlalu sedikit untuk menahan validasi)')
        + f'. Menjalankan {n_steps} langkah gradien…')
    last_loss = None
    steps_run = 0
    losses = []
    stopped_early = False
    for _ in range(n_steps):
        loss = agent.train_step()
        if loss is not None:
            last_loss = loss
            steps_run += 1
            losses.append(loss)
            if should_stop(losses):
                log(f'stop-loss: divergensi terdeteksi di langkah {steps_run}, berhenti.')
                stopped_early = True
                break

    val_loss_after = _mean_val_loss(agent, val_transitions) if val_transitions else None
    log(f'Selesai: {steps_run} langkah, loss latih terakhir = {last_loss}')
    if val_loss_before is not None:
        delta = val_loss_after - val_loss_before
        verdict = 'MEMBAIK' if delta < -1e-4 else 'MEMBURUK' if delta > 1e-4 else 'TIDAK BERUBAH'
        log(f'Validasi (data yang TIDAK ikut dilatih): loss sebelum={val_loss_before:.4f} -> '
            f'sesudah={val_loss_after:.4f}  ({verdict})')
    else:
        log('Data terlalu sedikit untuk validasi tertahan -- tidak ada angka sebelum/sesudah yang bisa dipercaya.')

    return {'transitions_loaded': total_loaded, 'train_transitions': len(train_transitions),
            'val_transitions': len(val_transitions), 'steps_run': steps_run, 'final_loss': last_loss,
            'stopped_early': stopped_early, 'val_loss_before': val_loss_before, 'val_loss_after': val_loss_after}


def retrain_from_checkpoint(
    checkpoint_path: Union[str, Path],
    experience_paths: List[Union[str, Path]],
    output_path: Union[str, Path],
    n_steps: int = 500,
    log=print,
    val_fraction: float = 0.2,
) -> Optional[Path]:
    """Load a checkpoint, fine-tune on emulation experiences, save to output_path.

    Raises FileExistsError if output_path already exists (safe by default).
    Returns the path where the new checkpoint was saved, or None when no gradient step ran (nothing is saved).
    """
    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f'{output_path} sudah ada; pilih nama lain.')

    log(f'Memuat checkpoint dari {checkpoint_path.name}…')
    agent = MultiHeadDDQNAgent.load(checkpoint_path)
    agent.online.train()

    stats = retrain(agent, experience_paths, n_steps=n_steps, log=log, val_fraction=val_fraction)
    if stats['steps_run'] == 0:
        log('Tidak ada langkah gradien: checkpoint tidak disimpan.')
        return None

    extra = {
        'fine_tuned_from': str(checkpoint_path),
        'experiences': [str(p) for p in experience_paths],
        'transitions_loaded': stats['transitions_loaded'],
        'train_transitions': stats['train_transitions'],
        'val_transitions': stats['val_transitions'],
        'steps_run': stats['steps_run'],
        'final_loss': stats['final_loss'],
        'stopped_early': stats['stopped_early'],
        'val_loss_before': stats['val_loss_before'],
        'val_loss_after': stats['val_loss_after'],
        'timestamp': datetime.now().isoformat(timespec='seconds'),
    }

    agent.save(output_path, extra=extra)
    log(f'Checkpoint baru disimpan ke {output_path}')
    return output_path


def retrain_after_run(runs_root, checkpoint_path, output_path, log=print) -> Optional[Path]:
    """Step 10, automatic (figure 6): after a RL+LLM run that accepted LLM actions, fine-tune on the experiences of all
    Caldera runs under runs_root. The result is a candidate file at output_path; the checkpoint in use is not changed.
    Returns None when there are no experiences or no gradient step could run."""
    paths = sorted(Path(runs_root).glob('*/experience.npz'))
    if not paths:
        return None
    return retrain_from_checkpoint(checkpoint_path, paths, output_path, log=log)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _main():
    p = argparse.ArgumentParser(description='Fine-tune RL agent from Caldera emulation experiences.')
    p.add_argument('--checkpoint', required=True, help='Input checkpoint (.pt)')
    p.add_argument('--experiences', nargs='+', required=True,
                   help='Experience files or glob patterns (.npz)')
    p.add_argument('--out', required=True, help='Output checkpoint path (.pt)')
    p.add_argument('--steps', type=int, default=500, help='Gradient steps (default 500)')
    p.add_argument('--val-fraction', type=float, default=0.2,
                   help='Fraction of transitions held out for before/after validation (default 0.2)')
    args = p.parse_args()

    paths = []
    for pattern in args.experiences:
        matched = glob.glob(pattern, recursive=True)
        paths.extend(matched if matched else [pattern])

    retrain_from_checkpoint(args.checkpoint, paths, args.out, n_steps=args.steps, val_fraction=args.val_fraction)


if __name__ == '__main__':
    _main()

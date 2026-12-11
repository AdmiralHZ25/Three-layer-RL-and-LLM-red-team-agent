"""Inspect experience.npz files collected from Caldera emulation runs.

Usage:
  python check_experience.py                     # all runs/caldera/*/experience.npz
  python check_experience.py runs/caldera/20261211-115721/experience.npz

Prints per-file: transition count, action-index distribution, done/objective ratio,
reward mean/std, and a QUALITY verdict (Good / Low / Empty).
"""
import sys
import pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
DEFAULT_PATTERN = ROOT / 'runs' / 'caldera' / '*' / 'experience.npz'


def analyse(path: pathlib.Path):
    path = pathlib.Path(path)
    if not path.exists():
        print(f'  [MISSING] {path}')
        return

    # CalderaExperienceRecorder format: meta(scalar JSON), feature(N,D),
    # reward(N,), done(N,), duration(N,), mask(N,heads), next_count(N,), next_feat(M,D)
    data = np.load(path, allow_pickle=True)
    keys = list(data.files)

    # transitions = rows in 'feature' (or any 1-D array except meta)
    n = 0
    for k in ('feature', 'reward', 'done', 'duration'):
        if k in data:
            arr = data[k]
            if arr.ndim >= 1 and arr.shape:
                n = arr.shape[0]
                break

    meta = {}
    if 'meta' in data:
        try:
            import json as _json
            meta = _json.loads(str(data['meta'].item()))
        except Exception:
            pass

    heads = meta.get('heads', '?')
    print(f'  transitions : {n}  (heads={heads})')

    if 'reward' in data and n > 0:
        r = data['reward']
        print(f'  reward      : mean={r.mean():.3f}  std={r.std():.3f}'
              f'  min={r.min():.2f}  max={r.max():.2f}')

    if 'done' in data and n > 0:
        d = data['done']
        print(f'  done ratio  : {d.mean():.2%}  ({int(d.sum())}/{len(d)} steps marked done)')

    if 'mask' in data and n > 0:
        m = data['mask']   # shape (N, heads)
        mean_agreed = (m.sum(axis=1) >= (m.shape[1] / 2)).mean() if m.ndim == 2 else '?'
        print(f'  rl majority : {mean_agreed:.1%} steps where ≥½ heads agreed  (mask shape {m.shape})')

    if 'feature' in data and n > 0:
        feat_dim = data['feature'].shape[1] if data['feature'].ndim == 2 else '?'
        print(f'  feature dim : {feat_dim}')

    # Quality verdict
    if n == 0:
        verdict = 'EMPTY — no transitions, unusable for training'
    elif n < 5:
        verdict = 'LOW   — very few transitions (<5), marginal for training'
    elif n < 20:
        verdict = f'LOW   — {n} transitions, fine-tune possible but limited'
    else:
        verdict = f'GOOD  — {n} transitions, sufficient for fine-tuning'
    print(f'  quality     : {verdict}')


def main():
    if len(sys.argv) > 1:
        paths = [pathlib.Path(a) for a in sys.argv[1:]]
    else:
        paths = sorted(ROOT.glob('runs/caldera/*/experience.npz'))

    if not paths:
        print('No experience.npz files found.')
        return

    for p in paths:
        print(f'\n{p.relative_to(ROOT)}')
        analyse(p)


if __name__ == '__main__':
    main()

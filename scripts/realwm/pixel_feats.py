"""Stress-test baselines with NO trained world model (claim-stress-test #5).

Writes a feature file in extract.py's format, so principle.py/controls.py
run on it unchanged:
  --kind pixels   z = the frame downsampled to 16x16 RGB (768 numbers)
  --kind random   z, zh from a randomly initialised (untrained) LeWM
zh (the "prediction") for pixels is the current frame (no predictor).

Run: python scripts/realwm/pixel_feats.py --kind pixels \
        --data data/realwm/pendulum.h5 --out feats/pixels_pendulum.npz
     python scripts/realwm/pixel_feats.py --kind random --like ckpt/realwm/lewm_pendulum \
        --data data/realwm/pendulum.h5 --out feats/lewmrand_pendulum.npz
"""

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from train_wm import episode_split, load_h5  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', required=True, choices=['pixels', 'random'])
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--like', help='random: trained LeWM dir to copy shapes/action stats from')
    ap.add_argument('--side', type=int, default=16)
    args = ap.parse_args()

    if args.kind == 'random':
        import wm_models
        meta = json.load(open(os.path.join(args.like, 'meta.json')))
        torch.manual_seed(0)
        wm = wm_models.build('lewm', meta['act_in'])
        ck = args.out.replace('feats/', 'ckpt/realwm/').replace('.npz', '')
        wm_models.save(wm, ck, extra={'task': meta.get('task'), 'untrained': True,
                                      'action_mean': meta['action_mean'],
                                      'action_std': meta['action_std']})
        here = os.path.dirname(os.path.abspath(__file__))
        subprocess.run([sys.executable, os.path.join(here, 'extract.py'), '--wm', ck,
                        '--data', args.data, '--out', args.out], check=True)
        return

    d, L, O, task = load_h5(args.data)
    E, T = len(L), int(L[0])
    s = args.side
    px = d['pixels'].reshape(E, T, *d['pixels'].shape[1:])
    H = px.shape[2]
    k = H // s
    Z = np.zeros((E, T, s * s * 3), np.float16)
    for e in range(E):  # block-average 224 -> 16 (14x14 blocks)
        x = px[e, :, :k * s, :k * s].astype(np.float32) / 255.0
        Z[e] = x.reshape(T, s, k, s, k, 3).mean((2, 4)).reshape(T, -1)
    shp = lambda c: d[c].reshape(E, T, *d[c].shape[1:])  # noqa: E731
    tr, va = episode_split(E)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, z=Z, zh=Z[:, :-1].copy(), state=shp('state'), action=shp('action'),
             theta=shp('theta')[:, 0], limit=shp('limit'), train=tr, val=va,
             task=task, wm='pixels', kind='pixels')
    print(f'[pixels] wrote {args.out} z{Z.shape}')


if __name__ == '__main__':
    main()

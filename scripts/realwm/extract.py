"""Run a frozen world model over a dataset and save per-frame features.

Saves (npz): z (E,T,D) pooled encoder latents of the real frames,
zh (E,T-1,D) pooled predicted latents (zh[:, t] predicts frame t+1 from
history t-2..t and the action blocks), plus state/action/theta/limit and
the train/val episode split used by train_wm.py.

Run: python scripts/realwm/extract.py --wm ckpt/realwm/dinowm_pendulum \
        --data data/realwm/pendulum.h5 --out feats/dinowm_pendulum.npz
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import wm_models  # noqa: E402
from train_wm import episode_split, load_h5  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wm', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch-episodes', type=int, default=8)
    ap.add_argument('--max-episodes', type=int, default=None)
    ap.add_argument('--shuffle-frames', action='store_true',
                    help='stress test: shuffle frame order within each episode '
                         'before the world model sees it (states/actions untouched)')
    ap.add_argument('--pixel-noise', type=float, default=0.0,
                    help='stress test: Gaussian pixel noise, std in 0-255 units')
    ap.add_argument('--drop-frames', type=float, default=0.0,
                    help='stress test: each frame replaced by the previous one with this prob')
    args = ap.parse_args()

    dev = torch.device('cuda')
    d, L, O, task = load_h5(args.data, args.max_episodes)
    assert (L == L[0]).all(), 'expects equal-length episodes'
    E, T = len(L), int(L[0])
    wm = wm_models.load(args.wm).to(dev).eval()
    meta_p = os.path.join(args.wm, 'meta.json')
    act = d['action'].astype(np.float32)
    if os.path.exists(meta_p) and 'action_mean' in json.load(open(meta_p)):
        meta = json.load(open(meta_p))
        a_mean, a_std = np.array(meta['action_mean']), np.array(meta['action_std'])
    else:  # off-the-shelf checkpoint: its training stats are unknown
        a_mean, a_std = act.mean(0), act.std(0) + 1e-6
        print('[extract] no action stats in checkpoint; using this dataset\'s')
    act_n = ((act - a_mean) / a_std).astype(np.float32)
    if args.shuffle_frames:
        perms = np.random.default_rng(0).permuted(np.tile(np.arange(T), (E, 1)), axis=1)
        rows = lambda e: int(O[e]) + perms[e]  # noqa: E731
    else:
        rows = lambda e: slice(int(O[e]), int(O[e] + T))  # noqa: E731
    act_rows = lambda e: slice(int(O[e]), int(O[e] + T))  # noqa: E731
    nrng = np.random.default_rng(1)
    zc_path = os.path.join(args.wm, 'zcache.pt')
    zc = None
    if (os.path.exists(zc_path) and args.pixel_noise == 0 and args.drop_frames == 0
            and args.max_episodes is None):
        # frozen per-frame encoder: latents cached by train_wm.py; scrambling
        # frames = permuting their cached latents. Identical to re-encoding.
        zc = torch.load(zc_path)
        if len(zc) != len(d['pixels']):
            print(f'[extract] cache has {len(zc)} frames, data {len(d["pixels"])}: re-encoding')
            zc = None
        else:
            print(f'[extract] using cached latents {zc_path}')
    Z, ZH = [], []
    t0 = time.time()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for b in range(0, E, args.batch_episodes):
            eps = range(b, min(E, b + args.batch_episodes))
            px = None if zc is not None else torch.stack(
                [torch.from_numpy(d['pixels'][rows(e)]) for e in eps]).to(dev)
            if args.drop_frames > 0:
                drop = torch.from_numpy(nrng.random((len(px), T)) < args.drop_frames)
                drop[:, 0] = False
                for t in range(1, T):  # a dropped frame repeats the last shown one
                    px[drop[:, t], t] = px[drop[:, t], t - 1]
            if args.pixel_noise > 0:
                g = torch.Generator(device=dev).manual_seed(b)
                px = (px.float() + args.pixel_noise * torch.randn(
                    px.shape, device=dev, generator=g)).clamp(0, 255).to(torch.uint8)
            a = torch.stack([torch.from_numpy(act_n[act_rows(e)]) for e in eps]).to(dev)
            if zc is not None:
                idx = [torch.as_tensor(rows(e) if args.shuffle_frames
                                       else np.arange(int(O[e]), int(O[e] + T))) for e in eps]
                z = torch.stack([zc[i] for i in idx]).to(dev).float()
            else:
                z = wm.encode(px)
            zh = wm.predict_next(z, a)
            Z.append(wm.pool(z).float().cpu().half())
            ZH.append(wm.pool(zh).float().cpu().half())
            if b % (20 * args.batch_episodes) == 0:
                print(f'[extract] {b}/{E} {time.time() - t0:.0f}s', flush=True)
    Z, ZH = torch.cat(Z).numpy(), torch.cat(ZH).numpy()
    if zc is not None and args.shuffle_frames:  # last user of the cache
        os.remove(zc_path)
    tr, va = episode_split(E)
    shp = lambda k: d[k].reshape(E, T, *d[k].shape[1:])  # noqa: E731
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, z=Z, zh=ZH, state=shp('state'), action=shp('action'),
             theta=shp('theta')[:, 0], limit=shp('limit'), train=tr, val=va,
             task=task, wm=os.path.abspath(args.wm), kind=wm.kind)
    print(f'[extract] wrote {args.out} z{Z.shape} zh{ZH.shape} '
          f'({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()

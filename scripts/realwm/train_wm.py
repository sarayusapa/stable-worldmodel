"""Train (or fine-tune) LeWM / DINO-WM on a gen_dmc.py dataset.

Self-contained loop (no Lightning): random clips of HISTORY+1 consecutive
world-model steps; actions z-scored with dataset statistics (saved with the
checkpoint). LeWM: prediction MSE + 0.09 SIGReg (as in the LeWM recipe).
DINO-WM: MSE on frozen DINOv2 patch tokens.

Run: python scripts/realwm/train_wm.py --kind dinowm \
        --data data/realwm/pendulum.h5 --out ckpt/realwm/dinowm_pendulum \
        --epochs 10
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import wm_models  # noqa: E402
from stable_worldmodel.wm.loss import SIGReg  # noqa: E402


def load_h5(path, max_episodes=None):
    with h5py.File(path) as f:
        L, O = f['ep_len'][:], f['ep_offset'][:]
        if max_episodes:
            L, O = L[:max_episodes], O[:max_episodes]
        end = int(O[-1] + L[-1])
        d = {k: f[k][:end] for k in ('pixels', 'action', 'state', 'theta',
                                     'limit')}
        task = f.attrs['task']
    return d, L, O, task


def episode_split(n, val_frac=0.2):
    n_val = max(1, int(round(n * val_frac)))
    return np.arange(n - n_val), np.arange(n - n_val, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', required=True, choices=['lewm', 'pldm', 'dinowm'] + sorted(wm_models.FROZEN))
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--init', default=None, help='checkpoint dir to start from')
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--max-episodes', type=int, default=None)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    t_start = time.time()
    dev = torch.device('cuda')
    d, L, O, task = load_h5(args.data, args.max_episodes)
    tr_eps, _ = episode_split(len(L))
    H = wm_models.HISTORY
    starts = np.concatenate([O[e] + np.arange(L[e] - H) for e in tr_eps])
    act = d['action'].astype(np.float32)
    a_mean, a_std = act[starts].mean(0), act[starts].std(0) + 1e-6
    act_n = torch.tensor((act - a_mean) / a_std)
    pix = torch.from_numpy(d['pixels'])  # uint8, kept on CPU
    frozen = args.kind in wm_models.FROZEN

    if args.init:
        wm = wm_models.load(args.init)
    else:
        wm = wm_models.build(args.kind, act.shape[1])
    wm = wm.to(dev)
    zc = None
    if frozen:  # frozen encoder: encode every frame once, keep in RAM
        wm.eval()
        zs = []
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for i in range(0, len(pix), 1024):
                zs.append(wm.encode(pix[i:i + 1024][None].to(dev))[0].half().cpu())
                if i % 10240 == 0:
                    print(f'[train] cache {i}/{len(pix)} {time.time() - t_start:.0f}s', flush=True)
        zc = torch.cat(zs)
        del zs
        os.makedirs(args.out, exist_ok=True)  # reused by extract.py (frozen, per-frame encoder)
        torch.save(zc, os.path.join(args.out, 'zcache.pt'))
    lr = args.lr or (1e-4 if args.kind in ('lewm', 'pldm') else 5e-4)
    opt = torch.optim.AdamW(wm.trainable(), lr=lr,
                            weight_decay=1e-3 if args.kind in ('lewm', 'pldm') else 0.0)
    steps_per_epoch = len(starts) // args.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=args.epochs * steps_per_epoch,
        pct_start=0.05)
    sigreg = SIGReg(knots=17, num_proj=1024).to(dev) if args.kind == 'lewm' else None
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    log = []
    for ep in range(args.epochs):
        wm.train()
        if args.kind not in ('lewm', 'pldm'):
            wm.m.backbone.eval()
        perm = rng.permutation(starts)
        run = []
        for i in range(steps_per_epoch):
            s = perm[i * args.batch_size:(i + 1) * args.batch_size]
            idx = torch.tensor(s[:, None] + np.arange(H + 1)[None])
            a = act_n[idx].to(dev)
            if zc is not None:
                px, zb = None, zc[idx].to(dev, non_blocking=True).float()
            else:
                px, zb = pix[idx].to(dev, non_blocking=True), None
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss, parts = wm.loss(px, a, sigreg=sigreg, z=zb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wm.trainable(), 1.0)
            opt.step()
            sched.step()
            run.append(parts['pred'])
        msg = (f'[train] {args.kind} {task} epoch {ep + 1}/{args.epochs} '
               f'pred {np.mean(run):.5f} {time.time() - t0:.0f}s')
        print(msg, flush=True)
        log.append({'epoch': ep + 1, 'pred': float(np.mean(run))})
        wm_models.save(wm, args.out, extra={
            'task': task, 'action_mean': a_mean.tolist(),
            'action_std': a_std.tolist(), 'epochs_done': ep + 1,
            'data': os.path.abspath(args.data), 'log': log})
    print(f'[train] done {args.out} ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()

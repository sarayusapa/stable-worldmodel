"""Claim B test: does GROUNDING (fine-tuning the world model with the physics
path, as in the submitted PhysWM) make it carry / use physics?

Fine-tunes a trained LeWM on clips of K frames with three heads on top:
  L_wm   the usual LeWM loss (prediction MSE + 0.09 SIGReg)
  L_A    Path A: state decoder s_A(t+1) = dec(z_t, zhat_{t+1}, a_t),
         trained on the true next state (as in the paper)
  L_B    Path B: probe(context latents) -> theta -> frozen solver from the
         true state; matched to a target on the query transitions
Modes (the only thing that changes between runs):
  control  L_B trained but its gradient stops at the latent (probe input
           detached): same heads, same steps, NO grounding
  pathA    target = sg(Path A)   -- the submitted method
  data     target = true next state -- the strongest grounding
Afterwards the checkpoint is evaluated exactly like the frozen world
models (extract.py -> principle.py): does the predictor now follow theta
(E3), is theta more extractable (E4), did prediction quality suffer (E1)?

Run: python scripts/realwm/ground_wm.py --init ckpt/realwm/lewm_pendulum \
        --data data/realwm/pendulum.h5 --mode pathA --out ckpt/realwm/gB_lewm_pendulum_pathA
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

import wm_models  # noqa: E402
from dmc_physics import SOLVERS  # noqa: E402
from principle import Probe  # noqa: E402
from stable_worldmodel.wm.loss import SIGReg  # noqa: E402
from train_wm import episode_split, load_h5  # noqa: E402

K = 10          # frames per clip (9 transitions)
CTX = 6         # context transitions the probe reads; the rest are queries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--mode', required=True, choices=['control', 'pathA', 'data'])
    ap.add_argument('--alpha', type=float, default=1.0)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-steps', type=int, default=None, help='smoke test')
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = torch.device('cuda')

    d, L, O, task = load_h5(args.data)
    tr_eps, _ = episode_split(len(L))
    starts = np.concatenate([O[e] + np.arange(L[e] - K + 1) for e in tr_eps])
    meta0 = json.load(open(os.path.join(args.init, 'meta.json')))
    a_mean, a_std = np.array(meta0['action_mean']), np.array(meta0['action_std'])
    act = d['action'].astype(np.float32)
    act_n = torch.tensor((act - a_mean) / a_std, dtype=torch.float32)
    act_raw = torch.tensor(act)
    state = torch.tensor(d['state'], dtype=torch.float32)
    lim = torch.tensor(d['limit'], dtype=torch.float32)
    pix = torch.from_numpy(d['pixels'])
    # per-dimension scale of one step's change (as in principle.py)
    ds = (state[starts + 1] - state[starts])
    scale = ds.std(0).clamp_min(1e-6).to(dev)
    s_mu, s_sd = state.mean(0).to(dev), (state.std(0) + 1e-6).to(dev)

    wm = wm_models.load(args.init).to(dev)
    assert wm.kind == 'lewm', 'grounding needs a trainable encoder'
    solver = SOLVERS[task]().to(dev)
    D, A, S = 192, act.shape[1], state.shape[1]
    dec = nn.Sequential(nn.Linear(2 * D + A, 512), nn.GELU(), nn.Linear(512, 512),
                        nn.GELU(), nn.Linear(512, S)).to(dev)
    probe = Probe(3 * D + A, solver.theta_dim,
                  solver.raw_for(solver.theta_nominal)).to(dev)
    params = list(wm.trainable()) + list(dec.parameters()) + list(probe.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-3)
    steps_per_epoch = len(starts) // args.batch_size
    if args.max_steps:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)
    total = args.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total,
                                                pct_start=0.05)
    sigreg = SIGReg(knots=17, num_proj=1024).to(dev)
    rng = np.random.default_rng(args.seed)
    t0, log = time.time(), []

    def pw(pred, tgt, m):  # masked, scaled MSE per window
        e = (((pred - tgt) / scale) ** 2).mean(-1)
        e = torch.where(m > 0, e, torch.zeros_like(e))
        return (e * m).sum(-1) / m.sum(-1).clamp_min(1)

    for ep in range(args.epochs):
        wm.train()
        perm = rng.permutation(starts)
        run = {'wm': [], 'A': [], 'B': []}
        for i in range(steps_per_epoch):
            s = perm[i * args.batch_size:(i + 1) * args.batch_size]
            idx = torch.tensor(s[:, None] + np.arange(K)[None])
            px = pix[idx].to(dev, non_blocking=True)
            a_n = act_n[idx].to(dev)
            st, ar, m = state[idx].to(dev), act_raw[idx].to(dev), lim[idx].to(dev)
            m = 1.0 - m[:, :-1]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z = wm.encode(px)                               # (B, K, D)
                zh = wm.predict_next(z, a_n)                    # (B, K-1, D)
                pl = (zh - z[:, 1:]).pow(2).mean()              # LeWM prediction
                sl = sigreg(z.transpose(0, 1))
                l_wm = pl + 0.09 * sl
            z, zh = z.float(), zh.float()
            # Path A: decoded prediction of the next state (trained on data)
            sA = dec(torch.cat([z[:, :-1], zh, a_n[:, :-1]], -1)) * s_sd + s_mu
            l_A = pw(sA, st[:, 1:], m).mean()
            # Path B: probe on the context transitions -> theta -> solver
            feat = torch.cat([z[:, :CTX], a_n[:, :CTX], z[:, 1:CTX + 1],
                              z[:, 1:CTX + 1] - zh[:, :CTX]], -1)
            if args.mode == 'control':
                feat = feat.detach()                            # no grounding
            th = solver.bound(probe(feat))
            q = slice(CTX, K - 1)
            nq = K - 1 - CTX
            sB = solver(st[:, q], ar[:, q], th[:, None].expand(-1, nq, -1))
            tgt = st[:, 1:][:, q] if args.mode == 'data' else sA[:, q].detach()
            l_B = pw(sB, tgt, m[:, q]).clamp(max=1e4).mean()
            loss = l_wm + l_A + args.alpha * l_B
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            run['wm'].append(pl.item())
            run['A'].append(l_A.item())
            run['B'].append(l_B.item())
        rec = {'epoch': ep + 1, **{k: float(np.mean(v)) for k, v in run.items()}}
        log.append(rec)
        print(f"[ground] {task} {args.mode} epoch {ep + 1}/{args.epochs} "
              f"wm {rec['wm']:.5f} A {rec['A']:.4f} B {rec['B']:.4f} "
              f"{time.time() - t0:.0f}s", flush=True)
        wm_models.save(wm, args.out, extra={
            'task': task, 'action_mean': a_mean.tolist(), 'action_std': a_std.tolist(),
            'init': os.path.abspath(args.init), 'ground_mode': args.mode,
            'alpha': args.alpha, 'epochs_done': ep + 1, 'log': log,
            'data': os.path.abspath(args.data)})
    print(f'[ground] done {args.out} ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()

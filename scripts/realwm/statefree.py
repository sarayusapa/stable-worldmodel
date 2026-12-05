"""State-free probe training, graded on the actual physics (v6).

The probe never sees a ground-truth state during training. Everything it is
trained on comes from the frozen world model through a latent->state
decoder:
  equation start   s_hat_t     = dec(z_{t-1}, z_t, a_{t-1})
  equation target  'observed': s_hat_{t+1} = dec(z_t, z_{t+1}, a_t)
                   'imagined': dec(z_t, zhat_{t+1}, a_t)  (the WM's prediction)
The decoder is the ONLY place ground-truth states enter. It is trained on a
fraction of the training episodes (label budget 100% / 10% / 1%). The probe's
training also uses no joint-limit flags and no ground-truth state scale.

Grading is unchanged and on the actual physics: the probe's theta goes into
the equation with the TRUE current state, compared with MuJoCo's TRUE next
state, on held-out episodes (same metric as principle.py). Reference: the
same probe trained the usual way (ground-truth states), and default theta.

Run: python scripts/realwm/statefree.py --feats feats/lewm_reacher.npz \
        --out runs/realwm/v6/lewm_reacher_s0.json --seed 0
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from dmc_physics import SOLVERS  # noqa: E402
from principle import (C, W, Decoder, Probe, boot, fit_theta, pw_rmse,  # noqa: E402
                       r2, standardize, to_t, windows)


def flat(x):
    return x.reshape(-1, x.shape[-1])


def train_probe(solver, feats, s_in, a, tgt, mask, scale, steps, seed):
    """Like principle.train_probe, but every input is given explicitly."""
    torch.manual_seed(seed)
    probe = Probe(feats.shape[-1], solver.theta_dim,
                  solver.raw_for(solver.theta_nominal)).to(feats.device)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    T = s_in.shape[1]
    for _ in range(steps):
        i = torch.randint(0, len(s_in), (min(256, len(s_in)),), device=s_in.device)
        th = solver.bound(probe(feats[i].float()))[:, None].expand(-1, T, -1)
        e = pw_rmse(solver(s_in[i], a[i], th), tgt[i], scale, mask[i]) ** 2
        loss = e.clamp(max=1e4).mean()
        if not torch.isfinite(loss):
            continue
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
        opt.step()
        sched.step()
    return probe.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feats', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--probe-steps', type=int, default=3000)
    ap.add_argument('--dec-steps', type=int, default=8000)
    ap.add_argument('--budgets', default='1.0,0.1,0.01')
    ap.add_argument('--fit-steps', type=int, default=400,
                    help='direct per-window fit (system-identification baseline, #25)')
    args = ap.parse_args()
    t0 = time.time()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    F = dict(np.load(args.feats, allow_pickle=True))
    task, kind = str(F['task']), str(F['kind'])
    solver = SOLVERS[task]().to(dev)
    names = list(solver.theta_names)
    tr = windows(F, F['train'], stride=4)
    va = windows(F, F['val'], stride=W)
    Tr, Va = to_t(tr, dev), to_t(va, dev)
    q = slice(C, W - 1)
    Va['qmask'] = Va['mask'][:, q]
    keep = Va['qmask'].sum(1) >= 3
    Va = {k: v[keep] for k, v in Va.items()}
    ep_va = va['ep'][keep.cpu().numpy()]
    # ground-truth scale: used for GRADING only (same as principle.py)
    scale_gt = (Tr['sn'] - Tr['s']).reshape(-1, Tr['s'].shape[-1]).std(0).clamp_min(1e-6)

    def sub(theta):  # actual physics: true state in, true next state out
        th = theta[:, None].expand(-1, W - 1, -1)
        with torch.no_grad():
            pred = solver(Va['s'], Va['a'], th)
            return pw_rmse(pred[:, q], Va['sn'][:, q], scale_gt, Va['qmask'])

    def predict(probe, x):
        with torch.no_grad():
            return torch.cat([solver.bound(probe(x[i:i + 512].float()))
                              for i in range(0, len(x), 512)])

    n_max = int(np.bincount(ep_va.astype(int)).max())
    perm = torch.tensor(np.roll(np.arange(len(ep_va)), n_max + 1), device=dev)
    nom = solver.theta_nominal.expand(len(Va['s']), -1)
    e_def = sub(nom)

    # probe input: the v3 "paired" latent features, context steps 1..C-1 so
    # that the decoded start state s_hat_t (needs z_{t-1}) exists
    def paired(Wd):
        z, zn, zh = Wd['z'][:, 1:C], Wd['zn'][:, 1:C], Wd['zh'][:, 1:C]
        return torch.cat([z, Wd['a'][:, 1:C].to(z.dtype), zn, zn - zh], -1)

    p_tr, p_va = standardize(paired(Tr), paired(Va))
    a_ctx = Tr['a'][:, 1:C]

    def report(th):
        e = sub(th)
        return e, {
            'error': float(e.mean()),
            'shuffled': float(sub(th[perm]).mean()),
            'default_minus_probe': boot((e_def - e).cpu()),
            'r2_log_theta': dict(zip(names, r2(th.log().cpu(), Va['theta'].log().cpu()))),
        }

    out = {'task': task, 'wm': kind, 'feats': args.feats, 'seed': args.seed,
           'theta_names': names, 'default': float(e_def.mean()),
           'n_windows': {'train': len(Tr['s']), 'val': len(Va['s'])}}

    # reference: the usual probe, ground-truth states in and out
    ref = train_probe(solver, p_tr, Tr['s'][:, 1:C], a_ctx, Tr['sn'][:, 1:C],
                      Tr['mask'][:, 1:C], scale_gt, args.probe_steps, args.seed)
    e_ref, out['gt_supervised'] = report(predict(ref, p_va))
    # reference: direct per-window fit on the TRUE context states (the same 7
    # context transitions the state-free fit gets; labels at test time)
    raw_nom = solver.raw_for(nom).clone()
    ones_va = torch.ones(len(Va['s']), C - 1, device=dev)
    th_ft = fit_theta(solver, Va['s'][:, 1:C], Va['a'][:, 1:C], Va['sn'][:, 1:C],
                      Va['mask'][:, 1:C], scale_gt, raw_nom, args.fit_steps)
    _, out['direct_fit_true_states'] = report(th_ft)
    print(f"[ref] gt-supervised {out['gt_supervised']['error']:.4f} "
          f"(default {e_def.mean():.4f})", flush=True)

    # decoder input normalisation: latent/action stats only (no labels)
    zf = flat(Tr['z']).float()
    z_mu, z_sd = zf.mean(0), zf.std(0) + 1e-5
    del zf
    a_mu, a_sd = flat(Tr['a']).mean(0), flat(Tr['a']).std(0) + 1e-5

    def dec_in(z0, z1, act):
        return torch.cat([(z0.float() - z_mu) / z_sd, (z1.float() - z_mu) / z_sd,
                          (act - a_mu) / a_sd], -1)

    train_eps = np.asarray(F['train'])
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(train_eps)
    out['budgets'] = {}
    for b in [float(x) for x in args.budgets.split(',')]:
        n_lab = max(1, int(round(b * len(train_eps))))
        lab = torch.tensor(np.isin(tr['ep'], order[:n_lab]), device=dev)
        # one row per labelled transition (train windows overlap; dedupe by
        # using only each window's first 4 transitions = the stride)
        # slice first (a view), then index: never copies the full wide latent
        z0, z1 = flat(Tr['z'][:, :4][lab]), flat(Tr['zn'][:, :4][lab])
        aa, yy = flat(Tr['a'][:, :4][lab]), flat(Tr['sn'][:, :4][lab])
        s_mu, s_sd = yy.mean(0), yy.std(0) + 1e-6
        torch.manual_seed(args.seed)
        dec = Decoder(2 * z0.shape[-1] + aa.shape[-1], yy.shape[-1]).to(dev)
        opt = torch.optim.AdamW(dec.parameters(), lr=1e-3, weight_decay=1e-2)
        steps = args.dec_steps
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for _ in range(steps):
            i = torch.randint(0, len(z0), (min(1024, len(z0)),), device=dev)
            loss = (dec(dec_in(z0[i], z1[i], aa[i])) - (yy[i] - s_mu) / s_sd).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        dec.eval()

        def decode(za, zb, act, chunk=256):
            outs = []
            with torch.no_grad():
                for j in range(0, len(za), chunk):
                    x = dec_in(za[j:j + chunk], zb[j:j + chunk], act[j:j + chunk])
                    n, t = x.shape[:2]
                    outs.append((dec(flat(x)) * s_sd + s_mu).reshape(n, t, -1))
            return torch.cat(outs)

        D = decode(Tr['z'], Tr['zn'], Tr['a'])           # s_hat_{t+1}, t=0..W-2
        Dh = decode(Tr['z'][:, 1:C], Tr['zh'][:, 1:C], Tr['a'][:, 1:C])
        s_in = D[:, 0:C - 1]                              # s_hat_t, t=1..C-1
        tgt_obs = D[:, 1:C]                               # s_hat_{t+1}
        # state-free scale and mask: from decoded states, no limit flags
        scale_sf = flat(D[:, 1:] - D[:, :-1]).std(0).clamp_min(1e-6)
        ones = torch.ones(s_in.shape[:2], device=dev)
        # decoder quality on held-out episodes (graded with ground truth)
        Dv = decode(Va['z'], Va['zn'], Va['a'])
        floor = pw_rmse(Dv[:, q], Va['sn'][:, q], scale_gt, Va['qmask'])
        res = {'labelled_episodes': n_lab, 'decoder_floor': float(floor.mean())}
        # baseline (#25): no probe -- fit theta per held-out window directly to
        # its decoded context states (s_hat_t -> s_hat_{t+1}, 7 transitions)
        th_df = fit_theta(solver, Dv[:, 0:C - 1], Va['a'][:, 1:C], Dv[:, 1:C], ones_va,
                          scale_sf, raw_nom, args.fit_steps)
        e_df, res['direct_fit'] = report(th_df)
        res['direct_fit']['gt_minus_fit'] = boot((e_ref - e_df).cpu())
        print(f"[{b:g}] direct fit on decoded states: {res['direct_fit']['error']:.4f}", flush=True)
        for name, tgt in (('observed', tgt_obs), ('imagined', Dh)):
            pr = train_probe(solver, p_tr, s_in, a_ctx, tgt, ones, scale_sf,
                             args.probe_steps, args.seed)
            e, res[name] = report(predict(pr, p_va))
            res[name]['gt_minus_statefree'] = boot((e_ref - e).cpu())
            res[name]['fit_minus_probe'] = boot((e_df - e).cpu())
            print(f"[{b:g}] {name}: {res[name]['error']:.4f} (gt-supervised "
                  f"{out['gt_supervised']['error']:.4f}, default {e_def.mean():.4f}, "
                  f"decoder floor {res['decoder_floor']:.4f})", flush=True)
        out['budgets'][f'{b:g}'] = res
        del D, Dh, Dv

    out['seconds'] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, 'w'), indent=1)
    print(f'[done] {args.out} ({out["seconds"]}s)')


if __name__ == '__main__':
    main()

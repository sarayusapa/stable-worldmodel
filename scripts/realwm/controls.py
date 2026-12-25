"""Claim-A controls on one feature file (notes/claim-stress-test.md #3,5,6,13).

Always the v3 paired probe trained against the true next state, graded on
held-out query steps with the actual physics (same metric as principle.py).
Runs on any extract.py-format file, so the same script covers:
  #5  untrained encoder / raw pixels     (feats from pixel_feats.py)
  #3  scrambled time                     (feats from extract.py --shuffle-frames)
  #13 passive vs pushed episodes         (feats on gen_dmc.py --policy passive --kick)
and adds:
  #6  dummy parameter: the solver gets one extra entry the data held FIXED
      at 1 (gravity for pendulum/cartpole, upper-arm length for reacher).
      The probe starts it at 2. It should find ~1 for every episode and not
      invent per-episode variation (no correlation with the real theta).

For every probe it also splits theta into
  overall scale = mean of log theta (all masses and damping together) and
  ratios        = log theta minus that mean.
Without actions, physics says the overall scale is invisible (scaling every
mass and damping by k leaves free motion unchanged), so passive data should
give scale R^2 ~ 0. The equation's own best fit on the 8 context steps is
reported too: what the motion allows at most.

Run: python scripts/realwm/controls.py --feats feats/lewm_pendulum.npz \
        --out runs/realwm/ctrl/lewm_pendulum.json --dummy
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from dmc_physics import SOLVERS, with_dummy  # noqa: E402
from principle import (C, W, Probe, boot, fit_theta, pw_rmse, r2,  # noqa: E402
                       standardize, to_t, windows)


def paired(Wd, cs=slice(0, C)):
    z, zn, zh = Wd['z'][:, cs], Wd['zn'][:, cs], Wd['zh'][:, cs]
    return torch.cat([z, Wd['a'][:, cs].to(z.dtype), zn, zn - zh], -1)


def train_probe(solver, feats, Wd, scale, steps, seed, raw0, cs=slice(0, C), hidden=256):
    torch.manual_seed(seed)
    probe = Probe(feats.shape[-1], solver.theta_dim, raw0, hidden=hidden).to(feats.device)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    s, a, sn, m = (Wd[k][:, cs] for k in ('s', 'a', 'sn', 'mask'))
    for _ in range(steps):
        i = torch.randint(0, len(s), (min(256, len(s)),), device=s.device)
        th = solver.bound(probe(feats[i].float()))[:, None].expand(-1, s.shape[1], -1)
        loss = (pw_rmse(solver(s[i], a[i], th), sn[i], scale, m[i]) ** 2).clamp(max=1e4).mean()
        if not torch.isfinite(loss):
            continue
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
        opt.step()
        sched.step()
    return probe.eval()


def split_r2(th, true):
    """R^2 of overall scale (mean log theta) and of the ratios."""
    lp, lt = np.log(th), np.log(true)
    sp, st = lp.mean(1, keepdims=True), lt.mean(1, keepdims=True)
    return {'scale': r2(sp, st)[0],
            'ratios': float(np.mean(r2(lp - sp, lt - st)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feats', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--probe-steps', type=int, default=3000)
    ap.add_argument('--fit-steps', type=int, default=400)
    ap.add_argument('--dummy', action='store_true')
    ap.add_argument('--width', type=int, default=256,
                    help='probe MLP width (R7 selectivity sweep; 256 = the paper)')
    ap.add_argument('--ctx', type=int, default=C,
                    help='context steps the probe reads (the last k before the query)')
    ap.add_argument('--add-train', nargs='*', default=[],
                    help='more feature files; all their episodes become TRAINING episodes')
    ap.add_argument('--n-train', type=int, default=None,
                    help='use only the first N training episodes (data-scale test)')
    ap.add_argument('--extra-eval', nargs='*', default=[],
                    help='more feature files graded with the same probe (e.g. theta outside '
                         'the training range); all their episodes are used')
    args = ap.parse_args()
    t0 = time.time()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    F = dict(np.load(args.feats, allow_pickle=True))
    task, kind = str(F['task']), str(F['kind'])
    solver = SOLVERS[task]().to(dev)
    names = list(solver.theta_names)
    tr_list = [(F, np.asarray(F['train']))]
    for k, path in enumerate(args.add_train):
        Fk = dict(np.load(path, allow_pickle=True))
        tr_list.append((Fk, np.arange(len(Fk['state']))))
    n_avail = sum(len(e) for _, e in tr_list)
    n_use = min(args.n_train or n_avail, n_avail)
    parts, left, off = [], n_use, 0
    for Fk, eps in tr_list:
        if left <= 0:
            break
        wk = windows(Fk, eps[:left], stride=4)
        wk['ep'] = wk['ep'] + off  # unique episode ids across files
        parts.append(wk)
        left -= len(eps[:left])
        off += 100000
    tr = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    va = windows(F, F['val'], stride=W)
    Tr, Va = to_t(tr, dev), to_t(va, dev)
    kc = args.ctx
    cs = slice(C - kc, C)  # context: the last kc steps before the (fixed) query steps
    q = slice(C, W - 1)
    Va['qmask'] = Va['mask'][:, q]
    keep = Va['qmask'].sum(1) >= 3
    Va = {k: v[keep] for k, v in Va.items()}
    ep_va = va['ep'][keep.cpu().numpy()]
    scale = (Tr['sn'] - Tr['s']).reshape(-1, Tr['s'].shape[-1]).std(0).clamp_min(1e-6)
    true = Va['theta'].cpu().numpy()
    del tr_list

    def sub(sv, theta):
        th = theta[:, None].expand(-1, W - 1, -1)
        with torch.no_grad():
            return pw_rmse(sv(Va['s'], Va['a'], th)[:, q], Va['sn'][:, q], scale, Va['qmask'])

    def predict(sv, probe, x):
        with torch.no_grad():
            return torch.cat([sv.bound(probe(x[i:i + 512].float()))
                              for i in range(0, len(x), 512)])

    n_max = int(np.bincount(ep_va.astype(int)).max())
    perm = torch.tensor(np.roll(np.arange(len(ep_va)), n_max + 1), device=dev)
    nom = solver.theta_nominal.expand(len(Va['s']), -1)
    e_def, e_true = sub(solver, nom), sub(solver, Va['theta'])
    ctx = (Va['s'][:, cs], Va['a'][:, cs], Va['sn'][:, cs], Va['mask'][:, cs])
    th_fit = fit_theta(solver, *ctx, scale, solver.raw_for(nom).clone(), args.fit_steps)
    out = {'task': task, 'wm': kind, 'feats': args.feats, 'seed': args.seed,
           'ctx': kc, 'width': args.width, 'n_train_episodes': n_use, 'add_train': args.add_train,
           'theta_names': names, 'n_windows': {'train': len(Tr['s']), 'val': len(Va['s'])},
           'default': float(e_def.mean()), 'true_theta': float(e_true.mean()),
           'best_fit': {'error': float(sub(solver, th_fit).mean()),
                        'r2_log_theta': dict(zip(names, r2(np.log(th_fit.cpu().numpy()),
                                                           np.log(true)))),
                        'r2_split': split_r2(th_fit.cpu().numpy(), true)}}
    # extra evaluation sets (all episodes), prepared like the validation set
    extras = {}
    for path in args.extra_eval:
        Fk = dict(np.load(path, allow_pickle=True))
        Vk = to_t(windows(Fk, np.arange(len(Fk['state'])), stride=W), dev)
        Vk['qmask'] = Vk['mask'][:, q]
        kk = Vk['qmask'].sum(1) >= 3
        extras[os.path.basename(path)[:-4]] = {k: v[kk] for k, v in Vk.items()}
    xs = standardize(paired(Tr, cs), paired(Va, cs), *[paired(V, cs) for V in extras.values()])
    x_tr, x_va, x_ex = xs[0], xs[1], xs[2:]

    probe = train_probe(solver, x_tr, Tr, scale, args.probe_steps, args.seed,
                        solver.raw_for(solver.theta_nominal), cs, hidden=args.width)
    th = predict(solver, probe, x_va)
    e = sub(solver, th)
    out['probe'] = {'error': float(e.mean()),
                    'shuffled': float(sub(solver, th[perm]).mean()),
                    'default_minus_probe': boot((e_def - e).cpu()),
                    'r2_log_theta': dict(zip(names, r2(np.log(th.cpu().numpy()), np.log(true)))),
                    'r2_split': split_r2(th.cpu().numpy(), true)}
    # train-set error on (up to) 3000 train windows: memorisation check
    it = torch.randperm(len(x_tr), generator=torch.Generator().manual_seed(0))[:3000].to(dev)
    with torch.no_grad():
        th_tr = torch.cat([solver.bound(probe(x_tr[it[i:i + 512]].float()))
                           for i in range(0, len(it), 512)])
        e_tr = pw_rmse(solver(Tr['s'][it], Tr['a'][it], th_tr[:, None].expand(-1, W - 1, -1))[:, q],
                       Tr['sn'][it][:, q], scale, Tr['mask'][it][:, q])
    out['probe']['train_error'] = float(e_tr.mean())

    # multi-step rollouts over the 7 query steps (windows with no limit hits)
    def rollout(theta, V):
        s_, errs = V['s'][:, C], []
        with torch.no_grad():
            for j in range(W - 1 - C):
                s_ = solver(s_, V['a'][:, C + j], theta)
                errs.append(pw_rmse(s_[:, None], V['sn'][:, C + j][:, None], scale,
                                    torch.ones(len(s_), 1, device=dev)))
        return torch.stack(errs, 1)  # (N, horizon)
    full = Va['qmask'].min(1).values > 0
    r_def, r_pr, r_true = (rollout(t[full], {k: Va[k][full] for k in ('s', 'a', 'sn')})
                           for t in (nom, th, Va['theta']))
    out['rollout'] = {'n_windows': int(full.sum()), 'horizons': list(range(1, W - C)),
                      'default': r_def.mean(0).tolist(), 'probe': r_pr.mean(0).tolist(),
                      'true_theta': r_true.mean(0).tolist()}

    for (name, V), xe in zip(extras.items(), x_ex):
        tv = V['theta']
        with torch.no_grad():
            pe = torch.cat([solver.bound(probe(xe[i:i + 512].float())) for i in range(0, len(xe), 512)])
            def subx(t):
                return pw_rmse(solver(V['s'], V['a'], t[:, None].expand(-1, W - 1, -1))[:, q],
                               V['sn'][:, q], scale, V['qmask'])
            ed, ep_ = subx(solver.theta_nominal.expand(len(tv), -1)), subx(pe)
            et = subx(tv)
        out.setdefault('extra_eval', {})[name] = {
            'n_windows': len(tv), 'default': float(ed.mean()), 'probe': float(ep_.mean()),
            'true_theta': float(et.mean()), 'default_minus_probe': boot((ed - ep_).cpu()),
            'r2_log_theta': dict(zip(names, r2(np.log(pe.cpu().numpy()), np.log(tv.cpu().numpy())))),
            'r2_split': split_r2(pe.cpu().numpy(), tv.cpu().numpy())}
        print(f"[ctrl] extra {name}: probe {ed.mean():.4f}->{ep_.mean():.4f} (true {et.mean():.4f})",
              flush=True)

    print(f"[ctrl] {kind} {task}: probe {out['probe']['error']:.4f} default "
          f"{out['default']:.4f} best-fit {out['best_fit']['error']:.4f} | scale R2 "
          f"probe {out['probe']['r2_split']['scale']:.2f} fit "
          f"{out['best_fit']['r2_split']['scale']:.2f}", flush=True)

    if args.dummy:
        sd = with_dummy(task).to(dev)
        init = torch.cat([sd.theta_nominal[:-1], sd.theta_nominal[-1:] * 2.0])
        true_d = torch.cat([Va['theta'], torch.ones_like(Va['theta'][:, :1])], -1)
        e_def_d = sub(sd, init.expand(len(Va['s']), -1))  # real theta at 1, dummy at 2
        pd = train_probe(sd, x_tr, Tr, scale, args.probe_steps, args.seed, sd.raw_for(init), cs)
        thd = predict(sd, pd, x_va)
        ed = sub(sd, thd)
        dmy = thd[:, -1].cpu().numpy()
        lt = np.log(true)
        out['dummy'] = {
            'name': sd.theta_names[-1], 'true_value': 1.0, 'start_value': 2.0,
            'error': float(ed.mean()), 'error_at_start': float(e_def_d.mean()),
            'error_true_all': float(sub(sd, true_d).mean()),
            'value_median': float(np.median(dmy)),
            'value_iqr': [float(np.percentile(dmy, 25)), float(np.percentile(dmy, 75))],
            'log_value_std': float(np.log(dmy).std()),
            'corr_with_real_log_theta': dict(zip(names, [
                float(np.corrcoef(np.log(dmy), lt[:, j])[0, 1]) for j in range(len(names))])),
            'r2_log_theta_real': dict(zip(names, r2(np.log(thd[:, :-1].cpu().numpy()), lt))),
            'minus_normal_probe': boot((e - ed).cpu())}
        print(f"[ctrl] dummy {sd.theta_names[-1]}: median {out['dummy']['value_median']:.3f} "
              f"IQR {out['dummy']['value_iqr']} error {out['dummy']['error']:.4f} "
              f"(normal probe {out['probe']['error']:.4f})", flush=True)

    out['seconds'] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, 'w'), indent=1)
    print(f'[done] {args.out} ({out["seconds"]}s)')


if __name__ == '__main__':
    main()

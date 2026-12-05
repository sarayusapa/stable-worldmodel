"""Solver audit for PokeWorld -- model-free checks on the frozen solver.

Diagnostic only (like validate_solvers.py): free theta is fitted here and
never in training. Inspired by vruga/deform (see notes/deform-lessons.md).

Checks
------
A. adequacy   per-channel, multi-horizon open-loop error of the solver
              under persistence / nominal / true / oracle theta, for each
              mismatch cell (drag_exponent, contact_exponent). The oracle
              is fitted on CONTEXT transitions and scored on QUERY
              transitions of the same window (honest held-out oracle).
              Also a per-window ridge local-linear baseline (the
              "is the equation worth it" rung of the ladder).
B. profile    profile likelihood of each theta coordinate: fix it at
              factor * true, refit the others per episode, record loss.
              Run with and without the touch channel in the loss --
              prediction: without touch only k/m and c/m are identified.
C. dt         integration convergence of the data itself (sim at dt vs
              dt/4).
D. gradient   fraction of transitions where d s_next / d theta_j != 0.

Run:  python scripts/smoke/solver_audit.py --out audit.json
"""

import argparse
import json
import time

import numpy as np
import torch

from stable_worldmodel.wm.physwm import build_solver, pokeworld_episodes
from stable_worldmodel.wm.physwm.data import PokeWorldSim

NAMES = ('mass', 'contact_stiffness', 'drag', 'poker_radius', 'object_radius')
CH = ('x', 'y', 'vx', 'vy', 'touch')


def episodes_to_windows(eps, window):
    """Non-overlapping windows -> s (W, T, 5), a (W, T, 2), theta (W, 5)."""
    S, A, TH = [], [], []
    for e in eps:
        L = e['state'].shape[0]
        for st in range(0, L - window + 1, window):
            S.append(e['state'][st:st + window])
            A.append(e['action'][st:st + window])
            TH.append(e['theta_true'])
    f = lambda x: torch.from_numpy(np.stack(x)).float()
    return f(S), f(A), f(TH)


def rollout(solver, s0, actions, theta):
    """Open-loop: s0 (W, D), actions (W, H, 2), theta (W, K) -> (W, H, D)."""
    out, s = [], s0
    for h in range(actions.shape[1]):
        s = solver(s[:, None], actions[:, h:h + 1], theta)[:, 0]
        out.append(s)
    return torch.stack(out, 1)


def one_step(solver, s, a, theta):
    """Teacher-forced one-step predictions over a window: (W, T-1, D)."""
    return solver(s[:, :-1], a[:, :-1], theta)


def fit_theta(solver, s, a, theta_init, mask_ch, steps, lr=0.05,
              fixed=None):
    """Free per-window theta on transitions of s/a (teacher-forced).

    fixed: optional (dim, values (W,)) -> that coordinate is pinned.
    mask_ch: channels included in the loss (bool tensor (D,)).
    Returns (theta (W,K), per-window loss (W,)).
    """
    raw = solver.raw_for(theta_init).clone().requires_grad_(True)
    opt = torch.optim.Adam([raw], lr=lr)
    scale = s.reshape(-1, s.shape[-1]).std(0).clamp_min(1e-6)

    def theta_of(r):
        th = solver.bound_theta(r)
        if fixed is not None:
            d, v = fixed
            th = torch.cat([th[:, :d], v[:, None], th[:, d + 1:]], 1)
        return th

    def loss_of(th):
        pred = one_step(solver, s, a, th)
        err = ((pred - s[:, 1:]) / scale).pow(2)[..., mask_ch]
        return err.mean(dim=(1, 2))

    for _ in range(steps):
        l = loss_of(theta_of(raw)).sum()
        opt.zero_grad()
        l.backward()
        opt.step()
    with torch.no_grad():
        th = theta_of(raw)
        return th, loss_of(th)


def ridge_local_linear(s, a, ctx, lam=1.0):
    """Per-window delta model s_{t+1} - s_t = W [s_t, a_t, 1] on
    standardised inputs, ridge-fitted on the first ctx transitions and
    rolled out open-loop on the rest. Returns (W, H, D)."""
    W_, T, D = s.shape
    feats = torch.cat([s, a], -1)
    mu = feats.reshape(-1, feats.shape[-1]).mean(0)
    sd = feats.reshape(-1, feats.shape[-1]).std(0).clamp_min(1e-6)
    z = lambda st, at: torch.cat(
        [(torch.cat([st, at], -1) - mu) / sd,
         torch.ones(*st.shape[:-1], 1)], -1)
    X = z(s[:, :ctx], a[:, :ctx])
    Y = s[:, 1:ctx + 1] - s[:, :ctx]
    eye = lam * torch.eye(X.shape[-1])
    Wt = torch.linalg.solve(X.transpose(1, 2) @ X + eye,
                            X.transpose(1, 2) @ Y)
    preds, cur = [], s[:, ctx]
    for h in range(ctx, T - 1):
        cur = cur + (z(cur, a[:, h])[:, None] @ Wt)[:, 0]
        preds.append(cur)
    return torch.stack(preds, 1)


def scaled_rmse(pred, target, scale):
    """Per-channel and mean scaled RMSE plus per-window values."""
    e = ((pred - target) / scale).pow(2)
    per_ch = e.mean(dim=(0, 1)).sqrt()
    per_win = e.mean(dim=(1, 2)).sqrt()
    return {
        'mean': float(e.mean().sqrt()),
        'per_channel': dict(zip(CH, map(float, per_ch))),
        'per_window_median': float(per_win.median()),
    }


def check_adequacy(args, drag_e, contact_e):
    eps, _ = pokeworld_episodes(args.episodes, args.length, seed=args.seed,
                                render=False, drag_exponent=drag_e,
                                contact_exponent=contact_e)
    s, a, th_true = episodes_to_windows(eps, args.window)
    solver = build_solver('pokeworld', dt=0.001, substeps=20)
    ctx = args.window // 2
    scale = s.reshape(-1, 5).std(0).clamp_min(1e-6)
    q_s0, q_a, q_tgt = s[:, ctx], a[:, ctx:-1], s[:, ctx + 1:]
    H = q_tgt.shape[1]

    nominal = solver.theta_nominal.expand(len(s), -1)
    all_ch = torch.ones(5, dtype=torch.bool)
    th_oracle, _ = fit_theta(solver, s[:, :ctx + 1], a[:, :ctx + 1],
                             nominal.clone(), all_ch, args.steps)
    th_oracle_q, _ = fit_theta(solver, s[:, ctx:], a[:, ctx:],
                               nominal.clone(), all_ch, args.steps)
    perm = torch.randperm(len(s), generator=torch.Generator().manual_seed(0))

    res = {'cell': {'drag_exponent': drag_e, 'contact_exponent': contact_e},
           'windows': len(s), 'horizons': {}}
    srcs = {
        'nominal': nominal,
        'true': th_true,
        'true_shuffled': th_true[perm],
        'oracle_context': th_oracle,
        'oracle_query(in-sample ceiling)': th_oracle_q,
    }
    with torch.no_grad():
        roll = {k: rollout(solver, q_s0, q_a, v) for k, v in srcs.items()}
        roll['persistence'] = q_s0[:, None].expand(-1, H, -1)
        roll['local_linear(ridge, ctx)'] = ridge_local_linear(s, a, ctx)
        # constant velocity: one transition = 20 x 0.001 s, touch -> 0
        steps = torch.arange(1, H + 1).float()[None, :, None] * 0.02
        cv = q_s0[:, None].repeat(1, H, 1)
        cv[..., :2] = q_s0[:, None, :2] + steps * q_s0[:, None, 2:4]
        cv[..., 4] = 0.0
        roll['constant_velocity'] = cv
        tf = {k: one_step(solver, s[:, ctx:], a[:, ctx:], v)
              for k, v in srcs.items()}
    for h in sorted({1, min(3, H), H}):
        res['horizons'][f'H{h}'] = {
            k: scaled_rmse(v[:, :h], q_tgt[:, :h], scale)
            for k, v in roll.items()
        }
    res['one_step_teacher_forced'] = {
        k: scaled_rmse(v, q_tgt, scale) for k, v in tf.items()
    }
    res['one_step_teacher_forced']['persistence'] = scaled_rmse(
        s[:, ctx:-1], q_tgt, scale)
    # how far did the context oracle land from true theta (log ratio)?
    lr_ = (th_oracle[:, :3] / th_true[:, :3]).log().abs()
    res['oracle_vs_true_abs_log_ratio_median'] = dict(
        zip(NAMES[:3], map(float, lr_.median(0).values)))
    res['contact_fraction'] = float((s[..., 4] > 0).float().mean())
    return res


def check_profile(args):
    eps, _ = pokeworld_episodes(args.profile_episodes, args.length,
                                seed=args.seed + 7, render=False)
    s, a, th_true = episodes_to_windows(eps, args.length)  # whole episode
    solver = build_solver('pokeworld', dt=0.001, substeps=20)
    factors = [0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.6, 2.5, 4.0]
    out = {}
    masks = {
        'motion_and_touch': torch.ones(5, dtype=torch.bool),
        'motion_only': torch.tensor([1, 1, 1, 1, 0], dtype=torch.bool),
    }
    for mname, mask in masks.items():
        out[mname] = {}
        for d in range(5):
            curve = []
            for f in factors:
                v = (th_true[:, d] * f).clamp(solver.theta_lo[d],
                                              solver.theta_hi[d])
                best = None
                # two starts: true theta and nominal theta for free dims
                for init in (th_true, solver.theta_nominal.expand_as(th_true)):
                    _, l = fit_theta(solver, s, a, init.clone(), mask,
                                     args.steps, fixed=(d, v))
                    best = l if best is None else torch.minimum(best, l)
                curve.append((f, float(best.mean()),
                              float(best.std() / len(best) ** 0.5)))
            out[mname][NAMES[d]] = curve
            print(f'  profile[{mname}] {NAMES[d]:<18} '
                  + ' '.join(f'{f}:{l:.2e}' for f, l, _ in curve), flush=True)
    return {'factors': factors, 'curves': out}


def check_dt(args):
    """Is the data converged in dt? Same rng -> same theta/actions."""
    res = {}
    for k_hi in (False, True):
        kw = {'stiffness_range': (5000.0, 6000.0)} if k_hi else {}
        ref = PokeWorldSim(dt=0.001, substeps=20, **kw)
        fine = PokeWorldSim(dt=0.00025, substeps=80, **kw)
        a = [ref.rollout(np.random.default_rng(i), args.length)[0]
             for i in range(32)]
        b = [fine.rollout(np.random.default_rng(i), args.length)[0]
             for i in range(32)]
        a, b = np.stack(a), np.stack(b)
        sc = a.reshape(-1, 5).std(0) + 1e-6
        err = np.sqrt((((a - b) / sc) ** 2).mean(axis=(0, 1)))
        res['k_5000_6000' if k_hi else 'k_default'] = dict(
            zip(CH, map(float, err)))
    return res


def check_gradient(args):
    eps, _ = pokeworld_episodes(64, args.length, seed=args.seed + 3,
                                render=False)
    s, a, th = episodes_to_windows(eps, args.length)
    solver = build_solver('pokeworld', dt=0.001, substeps=20)
    cov = {}
    T1 = s.shape[1] - 1
    # per-transition sensitivity: jacobian of each transition wrt its theta
    flat_s = s[:, :-1].reshape(-1, 1, 5)
    flat_a = a[:, :-1].reshape(-1, 1, 2)
    flat_t = th.detach()[:, None].expand(-1, T1, -1).reshape(-1, 5)
    flat_t = flat_t.clone().requires_grad_(True)
    out = solver(flat_s, flat_a, flat_t)[:, 0]
    jac = torch.zeros(out.shape[0], 5, 5)
    for c in range(5):
        jac[:, c] = torch.autograd.grad(out[:, c].sum(), flat_t,
                                        retain_graph=True)[0]
    nz = (jac.abs() > 1e-9).any(1).float().mean(0)
    for d, n in enumerate(NAMES):
        cov[n] = float(nz[d])
    return {'fraction_transitions_with_nonzero_grad': cov}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=256)
    ap.add_argument('--profile-episodes', type=int, default=48)
    ap.add_argument('--length', type=int, default=48)
    ap.add_argument('--window', type=int, default=16)
    ap.add_argument('--steps', type=int, default=400)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--checks', default='adequacy,profile,dt,gradient')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(16)
    checks = args.checks.split(',')
    out = {'args': vars(args)}
    t0 = time.time()
    if 'dt' in checks:
        out['dt'] = check_dt(args)
        print('[dt]', json.dumps(out['dt']), flush=True)
    if 'gradient' in checks:
        out['gradient'] = check_gradient(args)
        print('[gradient]', json.dumps(out['gradient']), flush=True)
    if 'adequacy' in checks:
        out['adequacy'] = []
        for de, ce in [(1.0, 1.0), (1.5, 1.0), (2.0, 1.0), (1.0, 1.5),
                       (1.5, 1.5), (2.0, 1.5)]:
            r = check_adequacy(args, de, ce)
            out['adequacy'].append(r)
            hz = r['horizons']
            last = sorted(hz)[-1]
            print(f'[adequacy drag={de} contact={ce}] '
                  + '  '.join(f'{k}: H1 {hz["H1"][k]["mean"]:.3f} '
                              f'{last} {hz[last][k]["mean"]:.3f}'
                              for k in hz['H1']), flush=True)
            json.dump(out, open(args.out, 'w'), indent=1)
    if 'profile' in checks:
        out['profile'] = check_profile(args)
    out['seconds'] = time.time() - t0
    json.dump(out, open(args.out, 'w'), indent=1)
    print('wrote', args.out, f'{out["seconds"]:.0f}s')


if __name__ == '__main__':
    main()

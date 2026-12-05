"""Phase A of plan-v2: one cell of the structure map (mismatch x data).

One job = one (benchmark, solver mismatch, episode budget, encoder, seed).
It trains each condition on identical data and scores every one of them
with the same **non-circular** battery, all on held-out QUERY transitions
the probe never saw, all against the REAL next state:

Conditions
----------
* ``predictive``   alpha = 0. Path B exists but never trains; the latent is
  shaped by prediction alone. Kept for the R^2 / decodability comparison.
* ``posthoc``      the strong ungrounded baseline the reviewers asked for:
  the probe IS trained through the frozen solver, but its input is
  detached, so the shared trunk only ever sees L_A. Any gap between this
  and ``physwm`` is the effect of grounding on the representation, not
  the effect of having fitted a probe.
* ``physwm``       the method (alpha > 0, gradients reach the trunk).
* ``theta_oracle`` adds direct theta-label supervision -- a ceiling, not
  the method.

Battery (per condition)
-----------------------
1. ``prediction``    Path A / persistence / Path-B-vs-real / residual
   ||s_A - s_B|| on query transitions (normalized units).
2. ``r2``            own-probe and supervised ridge-ceiling R^2 for raw theta
   and for the trajectory-identifiable ratios (k/m, c/m).
3. ``substitution``  one-step solver RMSE vs the real next state on query
   transitions under: ``probe`` (the condition's own theta),
   ``probe_shuffled`` (another *episode's* probe theta -- the control the
   8.758 number lacked), ``true``, ``nominal``, ``oracle_context`` (a free
   theta fitted per window on the SAME context transitions the probe saw:
   the best any identifier could do with this solver) and
   ``oracle_query`` (fitted on the query itself: the solver-adequacy bound).
   Plus ``win_rate_vs_shuffled``: the fraction of windows where the probe
   beats its shuffled control (paired, per window).
4. ``rollout``       open-loop solver rollout over the query segment, RMSE
   at each horizon, same theta sources.
5. ``adequacy_gap``  oracle_query / persistence. >= 1 means the solver
   cannot beat "do nothing" even at its best theta -- grounding onto it is
   grounding onto the wrong physics.

``oracle_*`` and ``true``/``nominal`` do not depend on the condition, so
they are computed once per job and reported under ``solver``.

Run (local smoke):
    python scripts/eval/structure_map.py --episodes 32 --epochs 2 \
        --conditions posthoc,physwm --out /tmp/sm.json
"""

import argparse
import copy
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decodability import (  # noqa: E402
    bench_cfg,
    dynamics_coordinates,
    fmt,
    pooled_latents,
    prediction_metrics,
    probe_theta,
    ridge_probe,
    train,
)

from stable_worldmodel.wm.physwm import theta_r2  # noqa: E402


# ----------------------------------------------------------------------
# data collection
# ----------------------------------------------------------------------


@torch.no_grad()
def collect_windows(model, loader, device, max_windows=None):
    """Per-window physical states/actions, probe theta, labels, masks."""
    model.eval()
    S, A, TH, TT, EP, PA, ATT = [], [], [], [], [], [], []
    n = 0
    for batch in loader:
        batch = {
            k: v.to(device) if torch.is_tensor(v) else v
            for k, v in batch.items()
        }
        out = model(batch)
        th = out['theta']
        if th.dim() == 3:
            th = th.mean(1)
        S.append(batch['state'].float())
        A.append(batch['action'].float())
        TH.append(th.float())
        TT.append(batch['theta_true'].float())
        EP.append(batch['episode'])
        PA.append(out['state_a_phys'].float())
        att = getattr(model.probe, 'last_attn', None)
        if att is not None:
            ATT.append(att.float())
        n += len(th)
        if max_windows and n >= max_windows:
            break
    w = {
        'state': torch.cat(S),
        'action': torch.cat(A),
        'theta_probe': torch.cat(TH),
        'theta_true': torch.cat(TT),
        'episode': torch.cat(EP),
        'path_a': torch.cat(PA),
        'attn': torch.cat(ATT) if ATT else None,
        'loss_mask': model.state_loss_mask.to(device),
    }
    if max_windows:
        w = {k: (v[:max_windows] if k != 'loss_mask' and v is not None else v)
             for k, v in w.items()}
    T = w['state'].shape[1]
    _, query = model.physics_time_masks(T, device)
    w['query'] = query
    w['context'] = ~query
    return w


def cross_episode_perm(episode, gen, tries=20):
    """A permutation that maps each window to a window of ANOTHER episode."""
    n = len(episode)
    perm = torch.randperm(n, generator=gen).to(episode.device)
    for _ in range(tries):
        bad = episode[perm] == episode
        if not bad.any():
            break
        idx = bad.nonzero(as_tuple=False).flatten()
        repl = torch.randint(0, n, (len(idx),), generator=gen).to(episode.device)
        perm[idx] = repl
    return perm


# ----------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------


def per_window_rmse(pred, target, scale, mask):
    """(N, t, D) -> (N,) scaled RMSE over the masked state dims."""
    err = (pred[..., mask] - target[..., mask]) / scale[mask]
    return err.pow(2).mean(dim=(1, 2)).sqrt()


def one_step(solver, s, a, theta):
    return solver(s, a, theta.unsqueeze(1).expand(-1, s.shape[1], -1))


def fit_free_theta(solver, s, a, s_next, scale, mask, steps, lr=0.05,
                   init=None):
    """Diagnostic oracle: one FREE theta per window, fitted by Adam.

    Same role as ``scripts/smoke/validate_solvers.py::fit_theta`` -- the
    only places a free theta exists. Never used for training.
    """
    if init is None:
        raw = solver.nominal_raw().to(s.device).clone().repeat(len(s), 1)
    else:  # semi-amortised: start from a given theta (e.g. the probe's)
        raw = solver.raw_for(init.to(s.device)).clone()
    raw = raw.requires_grad_(True)
    opt = torch.optim.Adam([raw], lr=lr)
    for _ in range(steps):
        pred = one_step(solver, s, a, solver.bound_theta(raw))
        loss = (((pred - s_next)[..., mask]) / scale[mask]).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return solver.bound_theta(raw).detach()


@torch.no_grad()
def open_loop(solver, s0, a, theta):
    """Roll the solver from s0 (N, D) under actions a (N, H, A)."""
    s, preds = s0.unsqueeze(1), []
    for t in range(a.shape[1]):
        s = solver(s, a[:, t:t + 1], theta.unsqueeze(1))
        preds.append(s.squeeze(1))
    return torch.stack(preds, 1)


def summarize(x):
    x = x.float()
    # per-window values are kept so the aggregator can run paired
    # bootstrap tests across sources/conditions (same eval windows)
    return {'mean': float(x.mean()), 'median': float(x.median()),
            'per_window': [round(float(v), 6) for v in x.cpu()]}


def refine_battery(solver, w, scale, steps_list, init_name='theta_probe'):
    """Semi-amortised inference: K per-window solver steps on CONTEXT
    transitions from the probe's theta vs from nominal, scored on query."""
    s, a, m = w['state'], w['action'], w['loss_mask']
    q, c = w['query'], w['context']
    s_q, a_q, sn_q = s[:, :-1][:, q], a[:, :-1][:, q], s[:, 1:][:, q]
    s_c, a_c, sn_c = s[:, :-1][:, c], a[:, :-1][:, c], s[:, 1:][:, c]
    out = {}
    for K in steps_list:
        row = {}
        for src, init in (('probe', w[init_name]), ('nominal', None)):
            th = fit_free_theta(solver, s_c, a_c, sn_c, scale, m, K, init=init)
            with torch.no_grad():
                row[src] = summarize(per_window_rmse(
                    one_step(solver, s_q, a_q, th), sn_q, scale, m))
        out[str(K)] = row
    return out


def solver_battery(solver, w, scale, oracle_steps, gen):
    """Condition-independent sources: true, nominal, oracle fits."""
    s, a, m = w['state'], w['action'], w['loss_mask']
    q, c = w['query'], w['context']
    s_q, a_q, sn_q = s[:, :-1][:, q], a[:, :-1][:, q], s[:, 1:][:, q]
    s_c, a_c, sn_c = s[:, :-1][:, c], a[:, :-1][:, c], s[:, 1:][:, c]

    nominal = solver.theta_nominal.to(s.device).expand(len(s), -1)
    th_ctx = fit_free_theta(solver, s_c, a_c, sn_c, scale, m, oracle_steps)
    th_qry = fit_free_theta(solver, s_q, a_q, sn_q, scale, m, oracle_steps)
    perm = cross_episode_perm(w['episode'], gen)
    sources = {
        'true': w['theta_true'],
        'true_shuffled': w['theta_true'][perm],
        'nominal': nominal,
        'oracle_context': th_ctx,
        'oracle_query': th_qry,
    }
    with torch.no_grad():
        persistence = per_window_rmse(s_q, sn_q, scale, m)
        sub = {
            k: per_window_rmse(one_step(solver, s_q, a_q, th), sn_q, scale, m)
            for k, th in sources.items()
        }
    roll = rollout_curves(solver, s_q, a_q, sn_q, scale, m, sources)
    out = {
        'persistence': summarize(persistence),
        'substitution': {k: summarize(v) for k, v in sub.items()},
        'rollout': roll,
        'adequacy_gap': float(sub['oracle_query'].mean() / persistence.mean()),
        'adequacy_gap_context': float(
            sub['oracle_context'].mean() / persistence.mean()
        ),
    }
    return out, sources


def rollout_curves(solver, s_q, a_q, sn_q, scale, m, sources):
    curves = {}
    for k, th in sources.items():
        pred = open_loop(solver, s_q[:, 0], a_q, th)
        curves[k] = [
            float(per_window_rmse(pred[:, :h + 1], sn_q[:, :h + 1], scale, m).mean())
            for h in range(pred.shape[1])
        ]
    return curves


@torch.no_grad()
def condition_battery(solver, w, scale, gen):
    s, a, m, q = w['state'], w['action'], w['loss_mask'], w['query']
    s_q, a_q, sn_q = s[:, :-1][:, q], a[:, :-1][:, q], s[:, 1:][:, q]
    perm = cross_episode_perm(w['episode'], gen)
    sources = {
        'probe': w['theta_probe'],
        'probe_shuffled': w['theta_probe'][perm],
    }
    sub = {
        k: per_window_rmse(one_step(solver, s_q, a_q, th), sn_q, scale, m)
        for k, th in sources.items()
    }
    return {
        'substitution': {k: summarize(v) for k, v in sub.items()},
        'win_rate_vs_shuffled': float(
            (sub['probe'] < sub['probe_shuffled']).float().mean()
        ),
        'rollout': rollout_curves(solver, s_q, a_q, sn_q, scale, m, sources),
        'theta_probe_stats': theta_stats(solver, w['theta_probe']),
    }


@torch.no_grad()
def teacher_battery(solver, w, scale, top_frac=0.1):
    """Experiment A: does Path A (the teacher) carry the theta-dependent
    part of the dynamics, and does the probe?

    Delta_true = solver(true) - solver(nominal) is the part of s_next that
    depends on this episode's theta. For a predictor P, Delta_P = P -
    solver(nominal). theta-signal R^2 = 1 - |Delta_P - Delta_true|^2 /
    |Delta_true|^2 (1 = carries all of it, 0 = no better than nominal,
    < 0 = adds noise). Computed on all query steps and on the top
    ``top_frac`` most theta-sensitive steps (generic stand-in for
    "contact"). Also Path A / nominal RMSE on those step subsets.
    Delta_true equals real - nominal only in exact cells; under mismatch
    it is the *semantic* theta signal.
    """
    s, a, m, q = w['state'], w['action'], w['loss_mask'], w['query']
    s_q, a_q, sn_q = s[:, :-1][:, q], a[:, :-1][:, q], s[:, 1:][:, q]
    pa_q = w['path_a'][:, q]
    nominal = solver.theta_nominal.to(s.device).expand(len(s), -1)
    f = lambda th: one_step(solver, s_q, a_q, th)
    base = f(nominal)
    d_true = ((f(w['theta_true']) - base)[..., m] / scale[m]).flatten(0, 1)
    preds = {'path_a': pa_q, 'probe': f(w['theta_probe'])}
    deltas = {k: ((v - base)[..., m] / scale[m]).flatten(0, 1)
              for k, v in preds.items()}
    mag = d_true.pow(2).sum(-1)
    k = max(1, int(top_frac * len(mag)))
    sens = torch.zeros_like(mag, dtype=torch.bool)
    sens[mag.topk(k).indices] = True

    def r2(d, sel):
        return float(1 - (d[sel] - d_true[sel]).pow(2).sum()
                     / d_true[sel].pow(2).sum().clamp_min(1e-12))

    def rmse(pred, sel):
        e = ((pred - sn_q)[..., m] / scale[m]).flatten(0, 1)
        return float(e[sel].pow(2).mean().sqrt())

    def slope(d, sel):
        # least-squares gain of Delta_P on Delta_true: 1 = full theta signal
        # in the right direction, 0 = none (robust to P's unrelated error)
        x, y = d_true[sel].flatten(), d[sel].flatten()
        return float((x * y).sum() / x.pow(2).sum().clamp_min(1e-12))

    def corr(d, sel):
        x, y = d_true[sel].flatten(), d[sel].flatten()
        x, y = x - x.mean(), y - y.mean()
        return float((x * y).sum() / (x.norm() * y.norm()).clamp_min(1e-12))

    allsel = torch.ones_like(sens)
    out = {'frac_theta_energy_in_top': float(mag[sens].sum() / mag.sum()
                                             .clamp_min(1e-12))}
    for name, sel in (('all', allsel), ('sensitive', sens), ('rest', ~sens)):
        out[name] = {
            **{f'theta_signal_r2_{k_}': r2(d, sel) for k_, d in deltas.items()},
            **{f'theta_signal_slope_{k_}': slope(d, sel)
               for k_, d in deltas.items()},
            **{f'theta_signal_corr_{k_}': corr(d, sel)
               for k_, d in deltas.items()},
            'rmse_path_a': rmse(pa_q, sel),
            'rmse_nominal': rmse(base, sel),
            'rmse_probe': rmse(preds['probe'], sel),
            'theta_effect_rms': float(d_true[sel].pow(2).mean().sqrt()),
        }
    return out


def attention_battery(w, touch_index=4):
    """Where does the attention-pooled probe look? Frame t of the probe
    input is the predicted latent for t+1, so its contact flag is
    touch(state[t+1]) > 0. Reports the attention mass on contact frames vs
    their base rate (uniform attention would match the base rate)."""
    att = w.get('attn')
    if att is None or w['state'].shape[-1] <= touch_index:
        return None
    T = att.shape[1]
    contact = (w['state'][:, 1:T + 1, touch_index] > 0).float()
    has = contact.sum(1) > 0
    base = float(contact[has].mean()) if has.any() else float('nan')
    mass = float((att * contact)[has].sum(1).mean()) if has.any() else float('nan')
    ent = float(-(att.clamp_min(1e-12).log() * att).sum(1).mean())
    return {'attn_mass_on_contact_frames': mass,
            'contact_frame_base_rate': base,
            'windows_with_contact': float(has.float().mean()),
            'mean_entropy': ent, 'uniform_entropy': float(math.log(T)),
            'mean_attn_per_position': [round(float(v), 4) for v in att.mean(0)]}


def theta_stats(solver, th):
    """Probe theta spread and bound saturation (a parameter piled up at
    lo/hi is unidentified or mis-bounded -- see notes/deform-lessons.md)."""
    th = th.float().cpu()
    lo, hi = solver.theta_lo.cpu(), solver.theta_hi.cpu()
    u = (th - lo) / (hi - lo)
    out = {}
    for j, n in enumerate(solver.theta_names):
        out[n] = {
            'mean': float(th[:, j].mean()), 'std': float(th[:, j].std()),
            'frac_saturated': float(((u[:, j] < 0.01) | (u[:, j] > 0.99))
                                    .float().mean()),
        }
    return out


def r2_battery(model, tl, vl, device):
    names = list(model.solver.theta_names)
    z_tr, th_tr = pooled_latents(model, tl, device)
    z_va, th_va = pooled_latents(model, vl, device)
    out = {'decodable': fmt(theta_r2(ridge_probe(z_tr, th_tr, z_va, th_va),
                                     th_va, names), names)}
    dyn_tr, dyn_names = dynamics_coordinates(th_tr, names)
    dyn_va, _ = dynamics_coordinates(th_va, names)
    out['decodable_dyn'] = fmt(
        theta_r2(ridge_probe(z_tr, dyn_tr, z_va, dyn_va), dyn_va, dyn_names),
        dyn_names,
    )
    p_th, p_true = probe_theta(model, vl, device)
    out['own_probe'] = fmt(theta_r2(p_th, p_true, names), names)
    p_dyn, _ = dynamics_coordinates(p_th, names)
    t_dyn, _ = dynamics_coordinates(p_true, names)
    out['own_probe_dyn'] = fmt(theta_r2(p_dyn, t_dyn, dyn_names), dyn_names)
    return out


# ----------------------------------------------------------------------


def git_state():
    try:
        sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'],
                                             text=True).strip())
        return {'sha': sha, 'dirty': dirty}
    except Exception:  # noqa: BLE001
        return {'sha': 'unknown', 'dirty': None}


def nan_to_none(x):
    if isinstance(x, dict):
        return {k: nan_to_none(v) for k, v in x.items()}
    if isinstance(x, list):
        return [nan_to_none(v) for v in x]
    if isinstance(x, float) and math.isnan(x):
        return None
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--benchmark', default='pokeworld')
    ap.add_argument('--episodes', type=int, default=256)
    ap.add_argument('--length', type=int, default=48)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--alpha', type=float, default=1.0)
    ap.add_argument('--encoder', default='tiny_cnn', choices=['tiny_cnn', 'dinov2'])
    ap.add_argument('--window', type=int, default=16,
                    help='16 -> 8 context + 7 query transitions')
    ap.add_argument('--probe-hidden', type=int, default=0)
    ap.add_argument('--objective', default='state', choices=['state', 'jepa'],
                    help='jepa: trunk trained by latent prediction + SIGReg '
                         'only; state readout is a stopped passive teacher')
    ap.add_argument('--sigreg-weight', type=float, default=0.09)
    ap.add_argument('--drag-exponent', type=float, default=1.0)
    ap.add_argument('--contact-exponent', type=float, default=1.0)
    ap.add_argument('--conditions', default='predictive,posthoc,physwm,theta_oracle')
    ap.add_argument('--theta-weight', type=float, default=100.0)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--oracle-steps', type=int, default=400)
    ap.add_argument('--max-eval-windows', type=int, default=4096)
    ap.add_argument('--physics-target', default='path_a',
                    choices=['path_a', 'dataset'],
                    help='Path B target: Path A belief (method) or real s_next')
    ap.add_argument('--sigreg-mode', default='pooled', choices=['pooled', 'tokens'],
                    help='SIGReg on token-mean embedding or on every token')
    ap.add_argument('--no-tactile', action='store_true',
                    help='drop the touch token (pokeworld): tests whether '
                         'touch is what makes m/k/c individually identifiable')
    ap.add_argument('--no-amp', action='store_true')
    ap.add_argument('--device', default=(
        'cuda' if torch.cuda.is_available() else 'cpu'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--save-dir', default=None)
    ap.add_argument('--probe-time-pool', default='mean', choices=['mean', 'attn'],
                    help='probe pooling over context frames (attn: learned '
                         'per-frame weights, reported vs contact frames)')
    ap.add_argument('--refine-steps', default='',
                    type=lambda x: [int(v) for v in x.split(',') if v],
                    help='semi-amortised test-time steps, e.g. 10,50,200')
    args = ap.parse_args()

    if args.benchmark not in ('pokeworld', 'pendulum', 'cartpole_m', 'reacher') and (
        args.drag_exponent != 1.0 or args.contact_exponent != 1.0
    ):
        raise SystemExit('mismatch exponents only exist for pokeworld/pendulum/cartpole_m/reacher')

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    t0 = time.time()

    base = bench_cfg(
        args.episodes, args.length, encoder=args.encoder,
        probe_hidden=args.probe_hidden, window=args.window,
        benchmark=args.benchmark, tactile=not args.no_tactile,
    )
    base['objective'] = args.objective
    base['probe']['time_pool'] = args.probe_time_pool
    base['jepa'] = {'pred_weight': 1.0, 'sigreg_weight': args.sigreg_weight,
                    'sigreg_mode': args.sigreg_mode}
    if args.benchmark in ('pendulum', 'cartpole_m', 'reacher'):
        # --drag-exponent -> nonlinear damping in the data, linear in solver
        base['data']['sim'] = {'damping_exponent': args.drag_exponent}
    if args.benchmark == 'pokeworld':
        base['data']['sim'] = {
            'drag_exponent': args.drag_exponent,
            'contact_exponent': args.contact_exponent,
        }

    spec = {
        # label: (alpha, theta-label weight, detach probe input)
        'predictive': (0.0, 0.0, False),
        'posthoc': (args.alpha, 0.0, True),
        'physwm': (args.alpha, 0.0, False),
        'theta_oracle': (args.alpha, args.theta_weight, False),
    }
    labels = [c.strip() for c in args.conditions.split(',') if c.strip()]
    for lab in labels:
        if lab not in spec:
            raise SystemExit(f'unknown condition {lab!r}; choose from {list(spec)}')

    results, solver_out, windows = {}, None, None
    for lab in labels:
        alpha, sup, detach = spec[lab]
        cfg = copy.deepcopy(base)
        cfg['probe']['detach_input'] = detach
        tc = time.time()
        model, tl, vl = train(
            cfg, alpha, args.epochs, args.seed, device, lr=args.lr,
            batch_size=args.batch_size, theta_supervision=sup,
            amp=not args.no_amp, physics_target=args.physics_target,
        )
        windows = {'train': len(tl.dataset), 'val': len(vl.dataset)}
        gen = torch.Generator().manual_seed(args.seed)
        w = collect_windows(model, vl, device, args.max_eval_windows)
        flat = w['state'].reshape(-1, w['state'].shape[-1])
        scale = flat.std(0).clamp_min(1e-6)

        if solver_out is None:
            # identical data/solver for every condition (same seed) ->
            # compute the condition-independent sources once
            solver_out, _ = solver_battery(
                model.solver, w, scale, args.oracle_steps, gen
            )
        res = condition_battery(model.solver, w, scale, gen)
        res['teacher'] = teacher_battery(model.solver, w, scale)
        res['attention'] = attention_battery(w)
        if res['attention']:
            at = res['attention']
            print(f'[{lab}] attention on contact frames '
                  f'{at["attn_mass_on_contact_frames"]:.3f} vs base rate '
                  f'{at["contact_frame_base_rate"]:.3f} (entropy '
                  f'{at["mean_entropy"]:.2f}/{at["uniform_entropy"]:.2f})',
                  flush=True)
        if args.refine_steps:
            res['refine'] = refine_battery(model.solver, w, scale,
                                           args.refine_steps)
            print(f'[{lab}] refine probe-init vs nominal-init: ' + ' | '.join(
                f'K={K} {v["probe"]["mean"]:.4f} vs {v["nominal"]["mean"]:.4f}'
                for K, v in res['refine'].items()), flush=True)
        t_ = res['teacher']
        print(f'[{lab}] teacher theta-signal R2 (all/sensitive) '
              f'pathA {t_["all"]["theta_signal_r2_path_a"]:.3f}/'
              f'{t_["sensitive"]["theta_signal_r2_path_a"]:.3f}  '
              f'probe {t_["all"]["theta_signal_r2_probe"]:.3f}/'
              f'{t_["sensitive"]["theta_signal_r2_probe"]:.3f}  '
              f'| slope pathA {t_["all"]["theta_signal_slope_path_a"]:.3f} '
              f'probe {t_["all"]["theta_signal_slope_probe"]:.3f} | corr pathA '
              f'{t_["all"]["theta_signal_corr_path_a"]:.3f} probe '
              f'{t_["all"]["theta_signal_corr_probe"]:.3f}  '
              f'top10% holds {t_["frac_theta_energy_in_top"]:.2f} of theta energy',
              flush=True)
        res['prediction'] = prediction_metrics(model, vl, device)
        res['r2'] = r2_battery(model, tl, vl, device)
        res['train_seconds'] = time.time() - tc
        results[lab] = res
        print(f'[{lab}] probe {res["substitution"]["probe"]["mean"]:.4f}  '
              f'probe_shuffled {res["substitution"]["probe_shuffled"]["mean"]:.4f}  '
              f'win {res["win_rate_vs_shuffled"]:.2f}  '
              f'pathA {res["prediction"]["path_a_query_vs_dataset"]:.4f}  '
              f'persist {res["prediction"]["persistence_query_vs_dataset"]:.4f}',
              flush=True)

        if args.save_dir:
            d = Path(args.save_dir)
            d.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), d / f'{lab}_weights.pt')
            (d / f'{lab}_config.json').write_text(
                json.dumps({'cfg': cfg, 'alpha': alpha, 'theta_supervision': sup,
                            'args': vars(args)}, indent=2, default=str)
            )

    print(f'[solver] persistence {solver_out["persistence"]["mean"]:.4f}  '
          + '  '.join(f'{k} {v["mean"]:.4f}'
                      for k, v in solver_out['substitution'].items())
          + f'  adequacy_gap {solver_out["adequacy_gap"]:.3f}')

    payload = {
        'meta': dict(vars(args), windows=windows, git=git_state(),
                     device=str(device), seconds=time.time() - t0,
                     hardware=(torch.cuda.get_device_name(0)
                               if device.type == 'cuda' else 'cpu')),
        'solver': solver_out,
        'conditions': results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nan_to_none(payload), indent=2))
    print(f'wrote {out}')


if __name__ == '__main__':
    main()

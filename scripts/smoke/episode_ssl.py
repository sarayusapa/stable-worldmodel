"""Experiment B: episode-invariance JEPA SSL. Does it put theta in the latent?

theta is, by definition, the part of the dynamics that is constant within an
episode. So: encode two *disjoint* windows of the same episode, train each
embedding to predict the other (JEPA, no stop-grad), and use SIGReg (LeJEPA)
for anti-collapse. Nothing else -- no labels, no solver. Whatever survives
must be time-invariant and episode-specific; in PokeWorld that is ~theta.

State-based (x, y, vx, vy, touch + poker action), not pixels: this isolates
"can a label-free objective find theta in the data the oracle sees" from the
vision problem. Pixels are the follow-up if this works.

Encoders compared (same architecture: per-transition MLP, mean+max pool, MLP):
  random     untrained (what the architecture gives for free)
  ssl        episode-invariance JEPA + SIGReg              (label-free)
  solver     trained end-to-end through the frozen solver  (label-free, the
             equation is the only supervision -- amortised oracle_context)
  ssl_ft     ssl init, then the solver objective           (label-free)
  supervised regresses log theta                           (label ceiling)

Per encoder:
  * ridge R^2 of the embedding -> log m, log k, log c, log k/m, log c/m
    (window level and episode-averaged), on held-out episodes
  * a solver head on the FROZEN embedding (random/ssl; trained through the
    solver on context transitions only) -> theta
  * substitution: one-step solver RMSE on the 7 QUERY transitions that
    follow each 8-transition context window, vs nominal / true /
    oracle_context (free theta fitted on the same context).

Prediction (profile likelihood, notes/gpu-findings.md 1): with touch, ssl
recovers m and k; without touch only the ratios k/m and c/m.

Run: python scripts/smoke/episode_ssl.py --episodes 2048 --out runs/ssl.json
"""

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from stable_worldmodel.wm.loss import SIGReg
from stable_worldmodel.wm.physwm import build_solver, pokeworld_episodes

CTX, QRY = 8, 7


# ----------------------------------------------------------------------
# data


def make_data(n, length, seed, touch, drag_exp, contact_exp, relative=False):
    eps, _ = pokeworld_episodes(n, length, seed=seed, render=False,
                                drag_exponent=drag_exp,
                                contact_exponent=contact_exp)
    S = np.stack([e['state'] for e in eps])          # (N, L, 5)
    A = np.stack([e['action'] for e in eps])         # (N, L, 2)
    TH = np.stack([e['theta_true'] for e in eps])    # (N, 5)
    s, sn, a = S[:, :-1], S[:, 1:], A[:, :-1]
    keep = slice(None) if touch else slice(0, 4)
    # transition features: [inputs | s_{t+1} - s_t]  (touch dropped if asked)
    #   absolute: inputs = s_t, a_t
    #   relative: inputs = v_t, (touch_t), a_t - pos_t  -- translation
    #             invariant, so slow position drift cannot be the invariant
    if relative:
        inp = [s[..., 2:4]] + ([s[..., 4:5]] if touch else []) \
            + [a - s[..., 0:2]]
        inp = np.concatenate(inp, -1)
    else:
        inp = np.concatenate([s[..., keep], a], -1)
    X = np.concatenate([inp, (sn - s)[..., keep]], -1)
    t = lambda x: torch.tensor(x, dtype=torch.float32)
    return {'x': t(X), 's': t(s), 'a': t(a), 'sn': t(sn), 'theta': t(TH),
            'n_in': inp.shape[-1]}


def log_targets(theta):
    m, k, c = theta[:, 0], theta[:, 1], theta[:, 2]
    y = torch.stack([m.log(), k.log(), c.log(), (k / m).log(), (c / m).log()], 1)
    return y


TARGETS = ['log_m', 'log_k', 'log_c', 'log_k/m', 'log_c/m']


# ----------------------------------------------------------------------
# model


class Encoder(nn.Module):
    def __init__(self, d_in, d_emb=16, h=128):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(d_in, h), nn.GELU(),
                                 nn.Linear(h, h), nn.GELU())
        self.rho = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(),
                                 nn.Linear(h, d_emb))

    def forward(self, x):                      # (B, W, d_in)
        f = self.phi(x)
        return self.rho(torch.cat([f.mean(1), f.amax(1)], -1))


def mlp(d_in, d_out, h=128):
    return nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Linear(h, d_out))


# ----------------------------------------------------------------------
# solver helpers


class SolverHead(nn.Module):
    """embedding -> bounded theta; radii fixed at nominal (never varied)."""

    def __init__(self, solver, d_emb):
        super().__init__()
        self.solver = solver
        self.net = mlp(d_emb, 3)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('raw0', solver.nominal_raw().flatten()[:3].clone())

    def forward(self, e):
        raw = self.raw0 + self.net(e)
        nom = self.solver.theta_nominal.to(e.device).expand(len(e), -1)
        full_raw = torch.cat([raw, self.solver.raw_for(nom)[:, 3:]], 1)
        return self.solver.bound_theta(full_raw)


def solver_loss(solver, s, a, sn, theta, scale, dims, mode='mse', eps=1e-5):
    """s, a, sn: (B, T, .); theta (B, P).

    mse    : mean scaled squared error over all windows (shared-encoder
             gradient dominated by the few high-error / contact windows)
    logmse : mean over windows of log(per-window MSE + eps) -- d log L =
             dL / L, so every window's gradient is rescaled to its own
             error, like per-window Adam does for the free fit
    """
    pred = solver(s, a, theta[:, None].expand(-1, s.shape[1], -1))
    se = (((pred - sn) / scale)[..., dims]).pow(2)
    if mode == 'logmse':
        return (se.mean((1, 2)) + eps).log().mean()
    return se.mean()


def per_window_rmse(solver, s, a, sn, theta, scale, dims):
    with torch.no_grad():
        pred = solver(s, a, theta[:, None].expand(-1, s.shape[1], -1))
        return (((pred - sn) / scale)[..., dims]).pow(2).mean((1, 2)).sqrt()


def fit_free_theta(solver, s, a, sn, scale, dims, steps=400, lr=0.05,
                   init=None):
    """Per-window free theta (Adam, independent per window). ``init`` is a
    starting theta (B, P); default nominal. With an encoder's theta as
    init this is semi-amortised inference (K test-time solver steps)."""
    if init is None:
        init = solver.theta_nominal.to(s.device).expand(len(s), -1)
    raw = solver.raw_for(init.to(s.device)).clone().requires_grad_(True)
    opt = torch.optim.Adam([raw], lr=lr)
    for _ in range(steps):
        th = solver.bound_theta(raw)
        th = torch.cat([th[:, :3], solver.theta_nominal.to(s.device)
                        .expand(len(s), -1)[:, 3:]], 1)
        loss = solver_loss(solver, s, a, sn, th, scale, dims) * len(s)
        opt.zero_grad()
        loss.backward()
        opt.step()
    th = solver.bound_theta(raw).detach()
    return torch.cat([th[:, :3], solver.theta_nominal.to(s.device)
                      .expand(len(s), -1)[:, 3:]], 1)


# ----------------------------------------------------------------------
# training


def sample_pairs(x, B, W, gen):
    """Two disjoint length-W windows per episode, for B random episodes."""
    N, T, _ = x.shape
    ep = torch.randint(0, N, (B,), generator=gen)
    # first window start in [0, T-2W], second start >= first + W
    s1 = torch.randint(0, T - 2 * W + 1, (B,), generator=gen)
    s2 = s1 + W + (torch.rand(B, generator=gen) * (T - W - (s1 + W) + 1)
                   .float()).long()
    idx = torch.arange(W)
    w1 = x[ep[:, None], s1[:, None] + idx]
    w2 = x[ep[:, None], s2[:, None] + idx]
    swap = torch.rand(B, generator=gen) < 0.5          # random order
    w1[swap], w2[swap] = w2[swap].clone(), w1[swap].clone()
    return w1, w2


def train_ssl(enc, x, args, dev, gen):
    pred = mlp(args.d_emb, args.d_emb).to(dev)
    sig = SIGReg().to(dev)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()),
                            lr=1e-3, weight_decay=1e-4)
    lam = args.sigreg_weight
    log = []
    for it in range(args.ssl_steps):
        w1, w2 = sample_pairs(x, args.batch, CTX, gen)
        e1, e2 = enc(w1.to(dev)), enc(w2.to(dev))
        lp = 0.5 * (F.mse_loss(pred(e1), e2) + F.mse_loss(pred(e2), e1))
        ls = sig(torch.cat([e1, e2])[None])
        loss = (1 - lam) * lp + lam * ls
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 500 == 0 or it == args.ssl_steps - 1:
            log.append({'it': it, 'pred': float(lp), 'sigreg': float(ls)})
            print(f'  ssl it {it}: pred {float(lp):.4f} sigreg {float(ls):.3f}',
                  flush=True)
    return log


def train_ctx_pred(enc, x, n_in, args, dev, gen):
    """Context-conditioned dynamics prediction (label-free, no solver).

    e = enc(window 1); predict window 2's normalised deltas from
    (e, window-2 inputs). Window 2's own states are GIVEN, so information
    about *where* things are is useless to e; only how they move helps.
    """
    d_out = x.shape[-1] - n_in
    dyn = mlp(args.d_emb + n_in, d_out, h=256).to(dev)
    sig = SIGReg().to(dev)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(dyn.parameters()),
                            lr=1e-3, weight_decay=1e-4)
    log = []
    for it in range(args.ssl_steps):
        w1, w2 = sample_pairs(x, args.batch, CTX, gen)
        w1, w2 = w1.to(dev), w2.to(dev)
        e = enc(w1)
        inp = torch.cat([e[:, None].expand(-1, CTX, -1), w2[..., :n_in]], -1)
        lp = F.mse_loss(dyn(inp), w2[..., n_in:])
        ls = sig(e[None])
        loss = lp + args.ctx_sigreg_weight * ls
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 500 == 0 or it == args.ssl_steps - 1:
            log.append({'it': it, 'pred': float(lp), 'sigreg': float(ls)})
            print(f'  ctx_pred it {it}: pred {float(lp):.4f} '
                  f'sigreg {float(ls):.3f}', flush=True)
    return log


def ctx_batches(d, B, gen):
    """Random context windows: inputs (B, CTX, d_in) + their transitions."""
    N, T, _ = d['x'].shape
    ep = torch.randint(0, N, (B,), generator=gen)
    st = torch.randint(0, T - CTX + 1, (B,), generator=gen)
    idx = st[:, None] + torch.arange(CTX)
    g = lambda k: d[k][ep[:, None], idx]
    return g('x'), g('s'), g('a'), g('sn'), d['theta'][ep]


def train_solver(enc, head, d, scale, dims, args, dev, gen, train_enc):
    params = list(head.parameters()) + (list(enc.parameters()) if train_enc else [])
    opt = torch.optim.AdamW(params, lr=args.solver_lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.solver_steps)
    for it in range(args.solver_steps):
        x, s, a, sn, _ = ctx_batches(d, args.batch, gen)
        x, s, a, sn = (v.to(dev) for v in (x, s, a, sn))
        e = enc(x) if train_enc else enc(x).detach()
        loss = solver_loss(head.solver, s, a, sn, head(e), scale, dims,
                           mode=args.solver_loss)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if it % 1000 == 0 or it == args.solver_steps - 1:
            print(f'  solver it {it}: {float(loss.detach()):.5f}', flush=True)


def train_supervised(enc, d, args, dev, gen):
    head = mlp(args.d_emb, 5).to(dev)
    y_all = log_targets(d['theta'])
    mu, sd = y_all.mean(0), y_all.std(0)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()),
                            lr=1e-3, weight_decay=1e-4)
    for it in range(args.ssl_steps):
        x, _, _, _, th = ctx_batches(d, args.batch, gen)
        y = ((log_targets(th) - mu) / sd).to(dev)
        loss = F.mse_loss(head(enc(x.to(dev))), y)
        opt.zero_grad()
        loss.backward()
        opt.step()


# ----------------------------------------------------------------------
# evaluation


def eval_windows(d):
    """Per episode, non-overlapping (CTX context + QRY query) windows."""
    N, T, _ = d['x'].shape
    starts = list(range(0, T - CTX - QRY + 1, CTX + QRY))
    out = {k: [] for k in ('x', 's', 'a', 'sn', 'theta', 'ep')}
    for st in starts:
        out['x'].append(d['x'][:, st:st + CTX])
        for k in ('s', 'a', 'sn'):
            out[k].append(d[k][:, st:st + CTX + QRY])
        out['theta'].append(d['theta'])
        out['ep'].append(torch.arange(N))
    return {k: torch.cat(v) for k, v in out.items()}


@torch.no_grad()
def embed(enc, x, dev, bs=4096):
    return torch.cat([enc(x[i:i + bs].to(dev)).cpu() for i in range(0, len(x), bs)])


def ridge_r2(Ztr, Ytr, Zva, Yva, lam=1e-2):
    mu, sd = Ztr.mean(0), Ztr.std(0).clamp_min(1e-6)
    X = torch.cat([(Ztr - mu) / sd, torch.ones(len(Ztr), 1)], 1)
    W = torch.linalg.solve(X.T @ X + lam * len(X) * torch.eye(X.shape[1]), X.T @ Ytr)
    P = torch.cat([(Zva - mu) / sd, torch.ones(len(Zva), 1)], 1) @ W
    r2 = 1 - (P - Yva).pow(2).sum(0) / (Yva - Yva.mean(0)).pow(2).sum(0)
    return {n: round(float(v), 3) for n, v in zip(TARGETS, r2)}


def episode_mean(Z, ep):
    n = int(ep.max()) + 1
    out = torch.zeros(n, Z.shape[1]).index_add_(0, ep, Z)
    cnt = torch.zeros(n).index_add_(0, ep, torch.ones(len(ep)))
    return out / cnt[:, None]


def nuisance(w):
    """Per context window: mean x, mean y, mean speed, #contact steps."""
    s = w['s'][:, :CTX]
    sn = w['sn'][:, :CTX]
    return torch.stack([s[..., 0].mean(1), s[..., 1].mean(1),
                        s[..., 2:4].norm(dim=-1).mean(1),
                        (sn[..., 4] > 0).float().sum(1)], 1)


NUIS = ['mean_x', 'mean_y', 'mean_speed', 'n_contact']


def r2_block(enc, wtr, wva, dtr, dva, dev):
    Ztr, Zva = embed(enc, wtr['x'], dev), embed(enc, wva['x'], dev)
    nu = ridge_r2(Ztr, nuisance(wtr), Zva, nuisance(wva))
    nuis = {n: v for n, v in zip(NUIS, nu.values())}
    out = {'window': ridge_r2(Ztr, log_targets(wtr['theta']),
                              Zva, log_targets(wva['theta']))}
    Etr, Eva = episode_mean(Ztr, wtr['ep']), episode_mean(Zva, wva['ep'])
    out['episode'] = ridge_r2(Etr, log_targets(dtr['theta']),
                              Eva, log_targets(dva['theta']))
    out['nuisance'] = nuis
    return out


def substitution(solver, w, theta, scale, dims, dev):
    q = slice(CTX, CTX + QRY)
    s, a, sn = (w[k][:, q].to(dev) for k in ('s', 'a', 'sn'))
    return per_window_rmse(solver, s, a, sn, theta.to(dev), scale, dims).cpu()


def boot_ci(diff, n=2000, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(diff), (n, len(diff)), generator=g)
    m = diff[idx].mean(1)
    return [round(float(diff.mean()), 5), round(float(m.quantile(0.025)), 5),
            round(float(m.quantile(0.975)), 5)]


# ----------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=2048)
    ap.add_argument('--val-episodes', type=int, default=512)
    ap.add_argument('--length', type=int, default=48)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-touch', action='store_true')
    ap.add_argument('--drag-exponent', type=float, default=1.0)
    ap.add_argument('--contact-exponent', type=float, default=1.0)
    ap.add_argument('--d-emb', type=int, default=16)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--ssl-steps', type=int, default=6000)
    ap.add_argument('--solver-steps', type=int, default=4000)
    ap.add_argument('--sigreg-weight', type=float, default=0.1)
    ap.add_argument('--oracle-steps', type=int, default=400)
    ap.add_argument('--solver-lr', type=float, default=1e-3)
    ap.add_argument('--solver-loss', default='mse', choices=['mse', 'logmse'])
    ap.add_argument('--refine-steps', type=lambda x: [int(v) for v in x.split(',')],
                    default=[10, 50])
    ap.add_argument('--relative-inputs', action='store_true',
                    help='translation-invariant transition features')
    ap.add_argument('--ctx-sigreg-weight', type=float, default=0.01)
    ap.add_argument('--encoders', default='random,ssl,solver,ssl_ft,supervised')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()
    touch = not args.no_touch
    kw = dict(touch=touch, drag_exp=args.drag_exponent,
              contact_exp=args.contact_exponent, relative=args.relative_inputs)
    dtr = make_data(args.episodes, args.length, args.seed, **kw)
    dva = make_data(args.val_episodes, args.length, args.seed + 10_000, **kw)
    mu = dtr['x'].flatten(0, 1).mean(0)
    sd = dtr['x'].flatten(0, 1).std(0).clamp_min(1e-6)
    for d in (dtr, dva):
        d['x'] = (d['x'] - mu) / sd  # n_in stays an int
    solver = build_solver('pokeworld', dt=0.001, substeps=20).to(dev)
    scale = dtr['sn'].flatten(0, 1).std(0).clamp_min(1e-6).to(dev)
    # solver loss / score on every observed state channel
    dims = [0, 1, 2, 3, 4] if touch else [0, 1, 2, 3]
    wtr, wva = eval_windows(dtr), eval_windows(dva)
    d_in = dtr['x'].shape[-1]
    gen = torch.Generator().manual_seed(args.seed)

    res = {'meta': vars(args) | {'device': str(dev)}, 'encoders': {}}
    # condition-independent sources on the val windows
    c = slice(0, CTX)
    th_ctx = fit_free_theta(solver, *(wva[k][:, c].to(dev) for k in ('s', 'a', 'sn')),
                            scale, dims, steps=args.oracle_steps).cpu()
    nominal = solver.theta_nominal.cpu().expand(len(wva['theta']), -1)
    base = {
        'true': substitution(solver, wva, wva['theta'], scale, dims, dev),
        'nominal': substitution(solver, wva, nominal, scale, dims, dev),
        'oracle_context': substitution(solver, wva, th_ctx, scale, dims, dev),
    }
    ctx_args = [wva[k][:, c].to(dev) for k in ('s', 'a', 'sn')]
    for K in args.refine_steps:
        th_k = fit_free_theta(solver, *ctx_args, scale, dims, steps=K).cpu()
        base[f'nominal_refine{K}'] = substitution(solver, wva, th_k, scale,
                                                  dims, dev)
    res['solver'] = {k: float(v.mean()) for k, v in base.items()}
    res['solver']['oracle_context_r2'] = ridge_r2(
        log_targets(th_ctx), log_targets(wva['theta']),
        log_targets(th_ctx), log_targets(wva['theta']))
    print('[solver]', json.dumps(res['solver']), flush=True)

    encs = [e.strip() for e in args.encoders.split(',') if e.strip()]
    ssl_state = None
    for name in encs:
        print(f'== {name}', flush=True)
        torch.manual_seed(args.seed)
        enc = Encoder(d_in, args.d_emb).to(dev)
        r = {}
        if name == 'ssl':
            r['ssl_log'] = train_ssl(enc, dtr['x'], args, dev, gen)
            ssl_state = {k: v.clone() for k, v in enc.state_dict().items()}
        elif name == 'ssl_ft':
            if ssl_state is None:
                train_ssl(enc, dtr['x'], args, dev, gen)
            else:
                enc.load_state_dict(ssl_state)
        elif name == 'ctx_pred':
            r['ssl_log'] = train_ctx_pred(enc, dtr['x'], dtr['n_in'], args,
                                          dev, gen)
        elif name == 'supervised':
            train_supervised(enc, dtr, args, dev, gen)
        r['r2_embedding'] = r2_block(enc, wtr, wva, dtr, dva, dev)
        print(f'  R2 embedding (window): {r["r2_embedding"]["window"]}', flush=True)
        print(f'  R2 embedding (episode): {r["r2_embedding"]["episode"]}', flush=True)
        print(f'  R2 embedding (nuisance): {r["r2_embedding"]["nuisance"]}', flush=True)

        # solver head: frozen embedding (random/ssl/supervised) or end-to-end
        head = SolverHead(solver, args.d_emb).to(dev)
        train_enc = name in ('solver', 'ssl_ft')
        # NOTE ridge on log targets uses a linear readout; R2 ~ 0 with a
        # good substitution score means theta is there only nonlinearly
        train_solver(enc, head, dtr, scale, dims, args, dev, gen, train_enc)
        if train_enc:
            r['r2_embedding_after_solver'] = r2_block(enc, wtr, wva, dtr, dva, dev)
            print(f'  R2 after solver (window): '
                  f'{r["r2_embedding_after_solver"]["window"]}', flush=True)
        with torch.no_grad():
            th = torch.cat([head(embed(enc, wva['x'][i:i + 4096], dev).to(dev)).cpu()
                            for i in range(0, len(wva['x']), 4096)])
        r['own_theta_r2'] = ridge_r2(log_targets(th), log_targets(wva['theta']),
                                     log_targets(th), log_targets(wva['theta']))
        sub = substitution(solver, wva, th, scale, dims, dev)
        r['substitution'] = float(sub.mean())
        r['nominal_minus_probe'] = boot_ci(base['nominal'] - sub)
        r['probe_minus_oracle_context'] = boot_ci(sub - base['oracle_context'])
        r['refine'] = {}
        for K in args.refine_steps:
            th_k = fit_free_theta(solver, *ctx_args, scale, dims, steps=K,
                                  init=th).cpu()
            sk = substitution(solver, wva, th_k, scale, dims, dev)
            r['refine'][K] = {
                'substitution': float(sk.mean()),
                'vs_nominal_init': boot_ci(base[f'nominal_refine{K}'] - sk),
            }
        print('  semi-amortised (K steps from this init vs from nominal): '
              + ' | '.join(f'K={K} {v["substitution"]:.4f} vs '
                           f'{res["solver"][f"nominal_refine{K}"]:.4f} '
                           f'{v["vs_nominal_init"]}'
                           for K, v in r['refine'].items()), flush=True)
        print(f'  substitution {r["substitution"]:.4f} (nominal '
              f'{res["solver"]["nominal"]:.4f}, oracle_ctx '
              f'{res["solver"]["oracle_context"]:.4f}) nominal-probe '
              f'{r["nominal_minus_probe"]} | own theta R2 {r["own_theta_r2"]}',
              flush=True)
        res['encoders'][name] = r
    res['meta']['seconds'] = time.time() - t0
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=1)
    print(f'wrote {args.out} ({res["meta"]["seconds"] / 60:.1f} min)')


if __name__ == '__main__':
    main()

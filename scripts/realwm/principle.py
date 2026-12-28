"""Test the principle on a FROZEN world model: can theta be extracted from
its latent through the physics equation, without theta labels?

Input: extract.py features (one world model x one task). Windows of 16
frames: 8 context transitions (the probe may look at these) and 7 query
transitions (never seen; all grading happens here). Joint-limit
transitions are masked out. True theta is used ONLY for grading.

Experiments (keys in the output JSON):
  E0 solver      the equation vs real MuJoCo: copy baseline, default theta,
                 true theta, best fit from the context, identifiability
  E1 wm_quality  decode latents to states (MLP trained on real frames):
                 Path A = decoder(z_hat) vs copy baseline; decoder floor
  E2 readout     linear readout R^2 of log theta from the latent: single
                 frame / context-mean z / z_hat / prediction residual
  E3 tracking    does Path A's prediction move with theta? corr/slope of
                 [PathA - solver(default)] vs [solver(true) - solver(default)]
  E4 probe       probe(latent context) -> theta -> solver, trained against
                 (a) the real next state, (b) Path A's prediction; plus a
                 no-world-model control (probe on raw context states)
  E5 refine      K solver steps on the context from the probe's theta vs
                 from default theta

Run: python scripts/realwm/principle.py --feats feats/dinowm_pendulum.npz \
        --out runs/realwm/dinowm_pendulum.json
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

from dmc_physics import SOLVERS  # noqa: E402

W, C = 16, 8  # frames per window, context transitions


# ----------------------------------------------------------------- utils
def boot(d, n=4000, seed=0):
    d = np.asarray(d, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return {'mean': float(d.mean()), 'lo': float(lo), 'hi': float(hi),
            'sig': bool(lo > 0 or hi < 0)}


def pw_rmse(pred, tgt, scale, mask):
    e = (((pred - tgt) / scale) ** 2).mean(-1)
    e = torch.where(mask > 0, e, torch.zeros_like(e))  # NaN-safe masking
    return ((e * mask).sum(-1) / mask.sum(-1).clamp_min(1)).clamp_min(1e-12).sqrt()  # finite grad at 0 (PushT rests)


def r2(pred, y):
    pred, y = np.asarray(pred), np.asarray(y)
    return [float(1 - ((pred[:, j] - y[:, j]) ** 2).sum()
                  / ((y[:, j] - y[:, j].mean()) ** 2).sum())
            for j in range(y.shape[1])]


def ridge_r2(Xtr, ytr, Xva, yva):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd
    n = len(Xtr)
    cut = int(0.8 * n)
    best = None
    for alpha in [1e-1, 1, 10, 100, 1e3, 1e4]:
        w = _ridge(Xtr[:cut], ytr[:cut], alpha)
        s = np.mean(r2(Xtr[cut:] @ w[:-1] + w[-1], ytr[cut:]))
        if best is None or s > best[0]:
            best = (s, alpha)
    w = _ridge(Xtr, ytr, best[1])
    return r2(Xva @ w[:-1] + w[-1], yva), best[1]


def _ridge(X, y, alpha):
    Xb = np.concatenate([X, np.ones((len(X), 1))], 1)
    if Xb.shape[1] > Xb.shape[0]:  # dual form
        K = Xb @ Xb.T
        a = np.linalg.solve(K + alpha * np.eye(len(K)), y)
        return Xb.T @ a
    A = Xb.T @ Xb + alpha * np.eye(Xb.shape[1])
    return np.linalg.solve(A, Xb.T @ y)


def fit_theta(solver, s, a, sn, mask, scale, init_raw, steps, lr=0.05):
    raw = init_raw.clone().requires_grad_(True)
    opt = torch.optim.Adam([raw], lr=lr)
    for _ in range(steps):
        th = solver.bound(raw)[:, None].expand(-1, s.shape[1], -1)
        loss = pw_rmse(solver(s, a, th), sn, scale, mask).pow(2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return solver.bound(raw.detach())


# ---------------------------------------------------------------- windows
def windows(F, eps, stride, cf=False):
    T = F['state'].shape[1]
    keys = ['s', 'a', 'sn', 'mask', 'z', 'zn', 'zh', 'theta', 'ep']
    if cf and 'znom' in F:
        keys += ['znom', 'zrt']
    out = {k: [] for k in keys}
    for e in eps:
        for st in range(0, T - W + 1, stride):
            sl = slice(st, st + W - 1)
            out['s'].append(F['state'][e, sl])
            out['sn'].append(F['state'][e, st + 1:st + W])
            out['a'].append(F['action'][e, sl])
            out['mask'].append(1.0 - F['limit'][e, sl])
            out['z'].append(F['z'][e, sl])
            out['zn'].append(F['z'][e, st + 1:st + W])
            out['zh'].append(F['zh'][e, sl])
            out['theta'].append(F['theta'][e])
            out['ep'].append(e)
            if cf and 'znom' in F:  # counterfactual next-frame latents (default theta)
                out['znom'].append(F['znom'][e, sl])
                out['zrt'].append(F['zrt'][e, sl])
    return {k: np.stack(v) for k, v in out.items()}


BIG = 2048  # latent width above which features are kept in fp16 on GPU


def to_t(w, dev):
    out = {}
    for k, v in w.items():
        dt = (np.float16 if k in ('z', 'zn', 'zh', 'znom', 'zrt')
              and v.shape[-1] > BIG else np.float32)
        out[k] = torch.tensor(np.asarray(v, dt), device=dev)
    return out


# ----------------------------------------------------------------- models
class Decoder(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 512), nn.GELU(),
                                 nn.Linear(512, 512), nn.GELU(),
                                 nn.Linear(512, d_out))

    def forward(self, x):
        return self.net(x)


class Probe(nn.Module):
    """Per-context-step features -> MLP -> mean over steps -> raw theta."""

    def __init__(self, d_in, k, raw0, hidden=256):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(),
                               nn.Linear(hidden, hidden))
        self.head = nn.Sequential(nn.GELU(), nn.Linear(hidden, k))
        nn.init.zeros_(self.head[1].weight)
        nn.init.zeros_(self.head[1].bias)
        self.register_buffer('raw0', raw0)

    def forward(self, x):  # (N, C, d)
        return self.head(self.f(x).mean(1)) + self.raw0


class AttnProbe(nn.Module):
    """Fix 3: per-step features -> small transformer over the C context
    steps (steps can be compared with each other) -> CLS token -> raw theta.
    Same zero-init head as Probe, so it starts at default theta."""

    def __init__(self, d_in, k, raw0, hidden=256, layers=2, heads=4,
                 bottleneck=None, dropout=0.0):
        super().__init__()
        if bottleneck:  # v5 "small": squeeze each step to a few numbers first
            self.inp = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_in, bottleneck),
                                     nn.GELU(), nn.Linear(bottleneck, hidden))
        else:
            self.inp = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(),
                                     nn.Linear(hidden, hidden))
        self.pos = nn.Parameter(torch.zeros(1, C + 1, hidden))
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden))
        nn.init.normal_(self.pos, std=0.02)
        nn.init.normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(hidden, heads, 2 * hidden, dropout=dropout,
                                           activation='gelu', batch_first=True,
                                           norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, k)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer('raw0', raw0)

    def forward(self, x):  # (N, C, d)
        h = self.inp(x)
        h = torch.cat([self.cls.expand(len(h), -1, -1), h], 1) + self.pos[:, :h.shape[1] + 1]
        return self.head(self.norm(self.tf(h)[:, 0])) + self.raw0


def standardize(xtr, *xs, chunk=4096):
    """z-score with train stats; chunked so wide fp16 features never get a
    full fp32 copy on the GPU."""
    d = xtr.shape[-1]
    f = xtr.reshape(-1, d)
    s1 = torch.zeros(d, device=f.device, dtype=torch.float64)
    s2 = torch.zeros_like(s1)
    for i in range(0, len(f), chunk):
        c = f[i:i + chunk].double()
        s1 += c.sum(0)
        s2 += (c * c).sum(0)
    mu = s1 / len(f)
    sd = ((s2 / len(f) - mu * mu).clamp_min(0).sqrt() + 1e-5).float()
    mu = mu.float()
    out = []
    for x in (xtr, *xs):
        x = x.contiguous()
        y = torch.empty_like(x)
        xf, yf = x.view(-1, d), y.view(-1, d)
        for i in range(0, len(xf), chunk):
            yf[i:i + chunk] = ((xf[i:i + chunk].float() - mu) / sd).to(x.dtype)
        out.append(y)
    return out


def train_mlp(model, x, y, steps=3000, lr=1e-3, bs=512, mask=None):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n = len(x)
    for _ in range(steps):
        i = torch.randint(0, n, (min(bs, n),), device=x.device)
        loss = (model(x[i]) - y[i]).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return model


SMALL = dict(bottleneck=32, dropout=0.1)  # v5 anti-overfitting probe


def train_probe(solver, feats, w, scale, target, steps, log_mse=False, seed=0,
                attn=False, small=False):
    torch.manual_seed(seed)
    k = solver.theta_dim
    raw0 = solver.raw_for(solver.theta_nominal)
    if attn:
        probe = AttnProbe(feats.shape[-1], k, raw0, **(SMALL if small else {}))
    else:
        probe = Probe(feats.shape[-1], k, raw0)
    probe = probe.to(feats.device)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    s, a, m = w['s'][:, :C], w['a'][:, :C], w['mask'][:, :C]
    tgt = target[:, :C]
    n = len(s)
    for _ in range(steps):
        i = torch.randint(0, n, (min(256, n),), device=s.device)
        th = solver.bound(probe(feats[i].float()))[:, None].expand(-1, C, -1)
        e = pw_rmse(solver(s[i], a[i], th), tgt[i], scale, m[i]) ** 2
        e = e.clamp(max=1e4)  # a diverged rollout must not poison the batch
        loss = torch.log(e + 1e-6).mean() if log_mse else e.mean()
        if not torch.isfinite(loss):
            continue
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
        opt.step()
        sched.step()
    return probe.eval()  # eval mode: dropout off for evaluation


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feats', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--probe-steps', type=int, default=3000)
    ap.add_argument('--refine-steps', default='10,50,200')
    ap.add_argument('--fit-steps', type=int, default=400)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cf', default=None, help='counterfactual.py output')
    args = ap.parse_args()
    t0 = time.time()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    F = dict(np.load(args.feats, allow_pickle=True))
    if args.cf:
        cf = np.load(args.cf)
        for k in ('znom', 'zrt'):  # val episodes only; train rows stay zero
            full = np.zeros_like(F['zh'])
            full[cf['episodes']] = cf[k]
            F[k] = full
    task, kind = str(F['task']), str(F['kind'])
    solver = SOLVERS[task]().to(dev)
    names = list(solver.theta_names)
    tr = windows(F, F['train'], stride=4)
    va = windows(F, F['val'], stride=W, cf=True)
    Tr, Va = to_t(tr, dev), to_t(va, dev)
    q = slice(C, W - 1)
    Va['qmask'] = Va['mask'][:, q]
    keep = Va['qmask'].sum(1) >= 3
    Va = {k: v[keep] for k, v in Va.items()}
    va = {k: v[keep.cpu().numpy()] for k, v in va.items()}
    scale = (Tr['sn'] - Tr['s']).reshape(-1, Tr['s'].shape[-1]).std(0).clamp_min(1e-6)
    out = {'task': task, 'wm': kind, 'feats': args.feats, 'theta_names': names,
           'n_windows': {'train': len(Tr['s']), 'val': len(Va['s'])}}

    def query_err(pred):
        return pw_rmse(pred[:, q], Va['sn'][:, q], scale, Va['qmask'])

    def sub_train(theta, chunk=2048):  # same metric on the TRAIN windows
        errs = []
        with torch.no_grad():
            for i in range(0, len(theta), chunk):
                j = slice(i, i + chunk)
                th = theta[j][:, None].expand(-1, W - 1, -1)
                pred = solver(Tr['s'][j], Tr['a'][j], th)
                errs.append(pw_rmse(pred[:, q], Tr['sn'][j, q], scale, Tr['mask'][j, q]))
        return torch.cat(errs)

    def sub(theta):  # substitution: theta (N, K) -> per-window query error
        th = theta[:, None].expand(-1, W - 1, -1)
        with torch.no_grad():
            return query_err(solver(Va['s'], Va['a'], th))

    nom = solver.theta_nominal.expand(len(Va['s']), -1)
    def other_episode_perm(ep):
        # windows are grouped by episode; rolling past the largest group
        # guarantees every window gets a different episode's theta
        n_max = int(np.bincount(ep.astype(int)).max())
        p = np.roll(np.arange(len(ep)), n_max + 1)
        assert (ep[p] != ep).all()
        return torch.tensor(p, device=dev)

    perm = other_episode_perm(va['ep'])

    # ---------------- E0: the equation vs real MuJoCo
    with torch.no_grad():
        e_copy = query_err(Va['s'])
    e_def, e_true = sub(nom), sub(Va['theta'])
    e_shuf_true = sub(Va['theta'][perm])
    ctx = (Va['s'][:, :C], Va['a'][:, :C], Va['sn'][:, :C], Va['mask'][:, :C])
    th_fit = fit_theta(solver, *ctx, scale, solver.raw_for(nom).clone(),
                       args.fit_steps)
    e_fit = sub(th_fit)
    # identifiability: Fisher information on the 8 context steps
    eps_fd, noise = 0.02, 0.01
    J = []
    with torch.no_grad():
        for j in range(len(names)):
            lt = Va['theta'].log()
            up, dn = lt.clone(), lt.clone()
            up[:, j] += eps_fd
            dn[:, j] -= eps_fd
            f = lambda t: solver(ctx[0], ctx[1], t.exp()[:, None].expand(-1, C, -1))  # noqa: E731
            J.append(((f(up) - f(dn)) / (2 * eps_fd) / scale / noise)
                     * ctx[3][..., None])
    J = torch.stack(J, -1).flatten(1, 2)  # (N, C*S, K)
    Fi = J.transpose(1, 2) @ J + 1e-9 * torch.eye(len(names), device=dev)
    crlb = torch.linalg.inv(Fi).diagonal(dim1=1, dim2=2).sqrt().median(0).values
    out['E0_solver'] = {
        'copy': float(e_copy.mean()), 'default': float(e_def.mean()),
        'true': float(e_true.mean()), 'true_shuffled': float(e_shuf_true.mean()),
        'best_fit_context': float(e_fit.mean()),
        'theta_effect_rel_copy': float(e_def.mean() / e_copy.mean()),
        'crlb_std_log_theta_8steps': dict(zip(names, map(float, crlb))),
        'best_fit_r2_log_theta': dict(zip(names, r2(th_fit.log().cpu(), Va['theta'].log().cpu()))),
    }
    print('[E0]', json.dumps(out['E0_solver']), flush=True)

    # ---------------- E1: world-model quality via a state decoder
    # A single frame carries no velocity, so the decoder reads the current
    # frame latent, the next (real or predicted) frame latent and the action
    # block: s_{t+1} = dec(z_t, z_{t+1}, a_t). Trained on real frame pairs.
    def flat(x):
        return x.reshape(-1, x.shape[-1])

    _zf = flat(Tr['z']).float()
    z_mu, z_sd = _zf.mean(0), _zf.std(0) + 1e-5
    del _zf
    a_mu, a_sd = flat(Tr['a']).mean(0), flat(Tr['a']).std(0) + 1e-5

    z_mu, z_sd = z_mu.float(), z_sd.float()

    def dec_in(z0, z1, act):
        return torch.cat([(z0.float() - z_mu) / z_sd, (z1.float() - z_mu) / z_sd,
                          (act - a_mu) / a_sd], -1)

    z0_tr, z1_tr, a_tr = flat(Tr['z']), flat(Tr['zn']), flat(Tr['a'])
    str_ = flat(Tr['sn'])
    s_mu, s_sd = str_.mean(0), str_.std(0) + 1e-6
    y_tr = (str_ - s_mu) / s_sd
    dec = Decoder(2 * z0_tr.shape[-1] + a_tr.shape[-1], str_.shape[-1]).to(dev)
    opt = torch.optim.AdamW(dec.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 8000)
    for _ in range(8000):  # batches built on the fly (DINO inputs are wide)
        i = torch.randint(0, len(z0_tr), (1024,), device=dev)
        loss = (dec(dec_in(z0_tr[i], z1_tr[i], a_tr[i])) - y_tr[i]).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    dec.eval()

    def decode(z0, z1, act, chunk=256):
        outs = []
        with torch.no_grad():
            for j in range(0, len(z0), chunk):
                a_, b_, c_ = z0[j:j + chunk], z1[j:j + chunk], act[j:j + chunk]
                n, t = a_.shape[:2]
                y = dec(flat(dec_in(a_, b_, c_))) * s_sd + s_mu
                outs.append(y.reshape(n, t, -1))
        return torch.cat(outs)

    dec_next = decode(Va['z'], Va['zn'], Va['a'])   # real next frame
    path_a = decode(Va['z'], Va['zh'], Va['a'])     # predicted next latent
    path_a_tr = decode(Tr['z'], Tr['zh'], Tr['a'])  # E4 target (b)
    e_floor, e_pa = query_err(dec_next), query_err(path_a)
    m3 = Va['qmask'][..., None]
    per_dim = (((dec_next - Va['sn']) / scale)[:, q] ** 2 * m3).sum((0, 1)) / m3.sum()
    out['E1_wm_quality'] = {
        'copy': float(e_copy.mean()), 'path_a': float(e_pa.mean()),
        'decoder_floor': float(e_floor.mean()),
        'decoder_floor_per_dim': dict(zip(solver.state_names,
                                          map(float, per_dim.sqrt().cpu()))),
        'path_a_vs_copy': float(e_pa.mean() / e_copy.mean()),
        'path_a_minus_copy': boot((e_copy - e_pa).cpu()),
    }
    print('[E1]', json.dumps(out['E1_wm_quality']), flush=True)

    # ---------------- E2: is theta linearly in the latent?
    ytr, yva = np.log(tr['theta']), np.log(va['theta'])
    res_tr = tr['zh'][:, :C] - tr['zn'][:, :C]
    res_va = va['zh'][:, :C] - va['zn'][:, :C]
    sets = {
        'single_frame_z': (tr['z'][:, 0], va['z'][:, 0]),
        'context_mean_z': (tr['z'][:, :C + 1].mean(1), va['z'][:, :C + 1].mean(1)),
        'context_mean_zhat': (tr['zh'][:, :C].mean(1), va['zh'][:, :C].mean(1)),
        'context_mean_residual': (res_tr.mean(1), res_va.mean(1)),
    }
    sets['all'] = tuple(np.concatenate([v[i] for v in sets.values()], 1)
                        for i in (0, 1))
    out['E2_readout_r2_log_theta'] = {}
    for k, (xt, xv) in sets.items():
        sc, alpha = ridge_r2(xt.astype(np.float64), ytr, xv.astype(np.float64), yva)
        out['E2_readout_r2_log_theta'][k] = dict(zip(names, sc))
    print('[E2]', json.dumps(out['E2_readout_r2_log_theta']), flush=True)

    # ---------------- E3: does Path A move with theta?
    with torch.no_grad():
        th_true = Va['theta'][:, None].expand(-1, W - 1, -1)
        th_nom = nom[:, None].expand(-1, W - 1, -1)
        base = solver(Va['s'], Va['a'], th_nom)
        d_true = ((solver(Va['s'], Va['a'], th_true) - base) / scale)[:, q]
        m = Va['qmask'][..., None].expand_as(d_true).bool()

        def track(pred):
            dp = ((pred - base) / scale)[:, q]
            x, y = d_true[m], dp[m]
            corr = float(torch.corrcoef(torch.stack([x, y]))[0, 1])
            slope = float((x * y).sum() / (x * x).sum())
            return {'corr': corr, 'slope': slope}

        out['E3_tracking'] = {
            'theta_effect_rms': float(d_true[m].pow(2).mean().sqrt()),
            'path_a_error_rms': float(((path_a - Va['sn']) / scale)[:, q][m].pow(2).mean().sqrt()),
            'path_a': track(path_a), 'decoder_floor': track(dec_next),
        }
    print('[E3]', json.dumps(out['E3_tracking']), flush=True)

    # ---------------- E3b: decoder-free check in latent space
    # znom = latent of the next frame re-simulated in MuJoCo with DEFAULT
    # theta from the same state and actions; zrt = same with the TRUE theta
    # (re-rendered; should equal zn up to rendering noise).
    if 'znom' in Va:
        mq = Va['qmask'][..., None].bool()

        def lat(x):
            return x[:, q]

        zn, zh, znom, zrt = (lat(Va[k]).float() for k in ('zn', 'zh', 'znom', 'zrt'))
        sd = z_sd  # per-feature scale (float32)
        d_true, d_pred = (zn - znom) / sd, (zh - znom) / sd
        mm = mq.expand_as(d_true)
        x, y = d_true[mm], d_pred[mm]
        rms = lambda v: float(v[mm].pow(2).mean().sqrt())  # noqa: E731
        out['E3b_latent_tracking'] = {
            'theta_effect_rms': rms(d_true),
            'prediction_error_rms': rms((zh - zn) / sd),
            'rerender_noise_rms': rms((zrt - zn) / sd),
            'corr': float(torch.corrcoef(torch.stack([x, y]))[0, 1]),
            'slope': float((x * y).sum() / (x * x).sum()),
        }
        print('[E3b]', json.dumps(out['E3b_latent_tracking']), flush=True)

    # ---------------- E4: probe on the frozen latent through the solver
    def ctx_feats(Wd):
        return torch.cat([Wd['z'][:, :C], Wd['zh'][:, :C]], -1)

    f_tr, f_va = standardize(ctx_feats(Tr), ctx_feats(Va))
    # paired latent probe (v3): per context step the probe sees the same
    # structure as the decoded-state probe, all label-free:
    #   [z_t, a_t, z_{t+1}, z_{t+1} - zhat_t]  (now, push, response, surprise)
    def paired_feats(Wd):
        z, zn, zh = Wd['z'][:, :C], Wd['zn'][:, :C], Wd['zh'][:, :C]
        return torch.cat([z, Wd['a'][:, :C].to(z.dtype), zn, zn - zh], -1)

    p_tr, p_va = standardize(paired_feats(Tr), paired_feats(Va))
    st_tr = torch.cat([Tr['s'][:, :C], Tr['a'][:, :C], Tr['sn'][:, :C]], -1)
    st_va = torch.cat([Va['s'][:, :C], Va['a'][:, :C], Va['sn'][:, :C]], -1)
    st_tr, st_va = standardize(st_tr, st_va)
    # decoded-state probe: states read out of the latent (frames 1..C only,
    # so nothing from the query leaks in): [s_hat(t), a_t, s_hat(t+1)]
    def dec_feats(Wd, D):
        return torch.cat([D[:, :C - 1], Wd['a'][:, 1:C], D[:, 1:C]], -1)

    D_tr = decode(Tr['z'], Tr['zn'], Tr['a'])
    ds_tr, ds_va = standardize(dec_feats(Tr, D_tr), dec_feats(Va, dec_next))
    variants = {
        'latent_target_data': (f_tr, f_va, Tr['sn'], False),
        'latent_target_data_logmse': (f_tr, f_va, Tr['sn'], True),
        'latent_target_path_a': (f_tr, f_va, path_a_tr, False),
        'latent_paired_target_data': (p_tr, p_va, Tr['sn'], False),
        'latent_paired_target_path_a': (p_tr, p_va, path_a_tr, False),
        # fix 3: attention over the context steps (same inputs as paired)
        'latent_paired_attn_target_data': (p_tr, p_va, Tr['sn'], False),
        'latent_paired_attn_target_path_a': (p_tr, p_va, path_a_tr, False),
        # v5: compressed (32 numbers per step) + dropout 0.1
        'latent_paired_attnsmall_target_data': (p_tr, p_va, Tr['sn'], False),
        'states_attn_target_data': (st_tr, st_va, Tr['sn'], False),
        'states_target_data': (st_tr, st_va, Tr['sn'], False),  # no-WM control
        'decoded_states_target_data': (ds_tr, ds_va, Tr['sn'], False),
    }
    out['E4_probe'] = {}
    e_def_tr = sub_train(solver.theta_nominal.expand(len(Tr['s']), -1))
    probe_theta = {}
    for name, (xt, xv, tgt, logm) in variants.items():
        probe = train_probe(solver, xt, Tr, scale, tgt, args.probe_steps,
                            log_mse=logm, seed=args.seed, attn='_attn' in name,
                            small='attnsmall' in name)
        with torch.no_grad():
            # chunked + cast: DINO features are kept in fp16 (memory)
            th = torch.cat([solver.bound(probe(xv[i:i + 512].float()))
                            for i in range(0, len(xv), 512)])
        probe_theta[name] = th
        with torch.no_grad():  # train-set error: overfitting check (v5)
            th_tr = torch.cat([solver.bound(probe(xt[i:i + 512].float()))
                               for i in range(0, len(xt), 512)])
        e_tr = sub_train(th_tr)
        e = sub(th)
        out['E4_probe'][name] = {
            'error': float(e.mean()),
            'shuffled': float(sub(th[perm]).mean()),
            'default_minus_probe': boot((e_def - e).cpu()),
            'shuffled_minus_probe': boot((sub(th[perm]) - e).cpu()),
            'r2_log_theta': dict(zip(names, r2(th.log().cpu(), Va['theta'].log().cpu()))),
            'train_error': float(e_tr.mean()),
            'train_default': float(e_def_tr.mean()),
            'r2_log_theta_train': dict(zip(names, r2(th_tr.log().cpu(),
                                                     Tr['theta'].log().cpu()))),
            'per_window': [round(float(v), 6) for v in e.cpu()],
        }
        print(f'[E4] {name}: {out["E4_probe"][name]["error"]:.5f} '
              f'(default {e_def.mean():.5f}, best fit {e_fit.mean():.5f})', flush=True)
    a = np.array(out['E4_probe']['latent_target_path_a']['per_window'])
    b = np.array(out['E4_probe']['latent_target_data']['per_window'])
    out['E4_path_a_minus_data'] = boot(a - b)
    c = np.array(out['E4_probe']['latent_paired_target_data']['per_window'])
    out['E4_paired_minus_old'] = boot(c - b)  # < 0: the paired probe is better
    d = np.array(out['E4_probe']['latent_paired_attn_target_data']['per_window'])
    out['E4_attn_minus_paired'] = boot(d - c)  # < 0: attention helps

    # ---------------- E5: refinement from the probe vs from default
    out['E5_refine'] = {}
    init = solver.raw_for(probe_theta['latent_target_data'])
    for K in [int(k) for k in args.refine_steps.split(',') if k]:
        tp = fit_theta(solver, *ctx, scale, init.clone(), K)
        tn = fit_theta(solver, *ctx, scale, solver.raw_for(nom).clone(), K)
        ep_, en = sub(tp), sub(tn)
        out['E5_refine'][str(K)] = {
            'from_probe': float(ep_.mean()), 'from_default': float(en.mean()),
            'default_init_minus_probe_init': boot((en - ep_).cpu())}
        print(f'[E5] K={K}: probe-init {ep_.mean():.5f} default-init {en.mean():.5f}', flush=True)
    for key, src in (('E5_refine_paired', 'latent_paired_target_data'),
                     ('E5_refine_attn', 'latent_paired_attn_target_data')):
        out[key] = {}
        init = solver.raw_for(probe_theta[src])
        for K in [int(k) for k in args.refine_steps.split(',') if k]:
            e = sub(fit_theta(solver, *ctx, scale, init.clone(), K))
            out[key][str(K)] = float(e.mean())

    out['seconds'] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, 'w'), indent=1)
    print(f'[done] {args.out} ({out["seconds"]}s)')


if __name__ == '__main__':
    main()

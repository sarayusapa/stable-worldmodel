"""R13 / R14: train the predictor to KEEP or USE θ, instead of handing θ to it.

Starting from a trained LeWM / PLDM, the predictor (+ action embedding, projection) is fine-tuned
on cached latents for --steps with the usual next-latent loss plus one auxiliary loss (encoder
frozen, so any change is in the predictor). Variants (same data, steps, seed):
  none           no auxiliary loss (matched extra-training control)
  persistence    R13: a frozen label-free probe P2 (pairs [z_t, a_t, z_t+1], trained through the
                 physics equation on real latents) must read the same θ from the model's own
                 8-step imagined rollout as from the episode's first real window
  utilisation    R14: states decoded (frozen decoder) from a 5-step imagined rollout must agree
                 with the solver run from the measured state with the probe's θ
No θ labels are used in training. Evaluation on held-out episodes:
  1-step / 5-step latent error relative to the original model
  imagined readability: R² of log θ (analysis only) from 8-step imagined windows (P2 features)
  probe on imagined windows: % of default-physics error removed by P2's reading
The fine-tuned predictor is saved as <save-dir>/control.pt (ThetaWM format, θ branch unused) so
wm_plan.py --variants frozen,control --tc-dir <save-dir> plans with it.

  python scripts/realwm/r13_aux.py --wm ckpt/realwm/lewm_cartpole --feats feats/lewm_cartpole.npz \
      --loss persistence --weight 1.0 --out runs/realwm/r13_aux/lewm_cartpole_persistence_w1_s0.json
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
from controls import paired, train_probe  # noqa: E402
from dmc_physics import SOLVERS  # noqa: E402
from principle import C, W, pw_rmse, r2, to_t, train_mlp, windows  # noqa: E402
from theta_cond import ThetaWM, rollout  # noqa: E402
from wm_plan import train_decoder  # noqa: E402

H = wm_models.HISTORY
KP = 8   # imagined steps read by the persistence probe
KU = 5   # imagined steps checked against the solver


def pairs(z, a, zn):
    return torch.cat([z, a.to(z.dtype), zn], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wm', required=True)
    ap.add_argument('--feats', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--loss', default='none', choices=['none', 'persistence', 'utilisation'])
    ap.add_argument('--weight', type=float, default=1.0)
    ap.add_argument('--steps', type=int, default=6000)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--probe-steps', type=int, default=3000)
    ap.add_argument('--save-dir', default=None)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(a.seed)
    dev = torch.device('cuda')
    F = dict(np.load(a.feats, allow_pickle=True))
    task = str(F['task'])
    solver = SOLVERS[task]().to(dev)
    names = list(solver.theta_names)
    tr_eps, va_eps = np.asarray(F['train']), np.asarray(F['val'])
    E, T = F['z'].shape[:2]

    # P2: label-free probe on pairs [z_t, a_t, z_t+1] (no surprise term: imagined latents have none)
    Tr = to_t(windows(F, tr_eps, stride=4), dev)
    scale = (Tr['sn'] - Tr['s']).reshape(-1, Tr['s'].shape[-1]).std(0).clamp_min(1e-6)
    xp = pairs(Tr['z'][:, :C], Tr['a'][:, :C], Tr['zn'][:, :C]).float()
    p_mu, p_sd = xp.reshape(-1, xp.shape[-1]).mean(0), xp.reshape(-1, xp.shape[-1]).std(0) + 1e-5
    P2 = train_probe(solver, (xp - p_mu) / p_sd, Tr, scale, a.probe_steps, a.seed, solver.raw_for(solver.theta_nominal))
    for p in P2.parameters():
        p.requires_grad_(False)
    del Tr, xp
    read = lambda f: torch.log(solver.bound(P2((f - p_mu) / p_sd)))  # noqa: E731  (N,C,d) -> log θ

    wm = wm_models.load(a.wm).to(dev).eval()
    meta = json.load(open(os.path.join(a.wm, 'meta.json')))
    act_raw = np.asarray(F['action'], np.float32)
    act = (act_raw - np.array(meta['action_mean'], np.float32)) / np.array(meta['action_std'], np.float32)
    Z = torch.tensor(np.asarray(F['z'], np.float32), device=dev)
    A = torch.tensor(act, device=dev)
    AR = torch.tensor(act_raw, device=dev)
    S = torch.tensor(np.asarray(F['state'], np.float32), device=dev)
    MK = torch.tensor(1.0 - np.asarray(F['limit'], np.float32), device=dev)
    with torch.no_grad():  # context θ per episode from its first real window (label-free)
        lth_ctx = read(pairs(Z[:, :C], AR[:, :C], Z[:, 1:C + 1]))
    decode = train_decoder(F, dev, 8000) if a.loss == 'utilisation' else None

    tr_e = torch.as_tensor(tr_eps, device=dev)
    va_e = torch.as_tensor(va_eps, device=dev)

    def imagine(m, e, t0_, k):
        """k-step rollout from true history up to t0_ (per-sample t0_), returns (B, k, D)."""
        hist = [Z[e, t0_ - H + 1 + j] for j in range(H)]
        outs = []
        for j in range(k):
            t = t0_ + j
            idx = t[:, None] + torch.arange(-H + 1, 1, device=dev)[None]
            nxt = m.step(torch.stack(hist[-H:], 1), A[e[:, None], idx], None)
            outs.append(nxt)
            hist.append(nxt)
        return torch.stack(outs, 1)

    m = ThetaWM(wm, len(names)).to(dev)
    opt = torch.optim.AdamW(m.params(), lr=a.lr, weight_decay=1e-3)
    m.train()
    hist_log = []
    for step in range(a.steps):
        e = tr_e[torch.randint(len(tr_e), (a.batch,), device=dev)]
        t = torch.randint(H - 1, T - 1, (a.batch,), device=dev)
        idx = t[:, None] + torch.arange(-H + 1, 1, device=dev)[None]
        pred = m.step(Z[e[:, None], idx], A[e[:, None], idx], None)
        base = (pred - Z[e, t + 1]).pow(2).mean()
        aux = torch.zeros((), device=dev)
        if a.loss == 'persistence':
            t0_ = torch.randint(max(H - 1, W), T - KP - 1, (a.batch,), device=dev)
            im = imagine(m, e, t0_, KP)  # z_hat t0+1 .. t0+KP
            zseq = torch.cat([Z[e, t0_][:, None], im], 1)
            aw = AR[e[:, None], t0_[:, None] + torch.arange(KP, device=dev)[None]]
            aux = (read(pairs(zseq[:, :-1], aw, zseq[:, 1:])) - lth_ctx[e]).pow(2).mean()
        elif a.loss == 'utilisation':
            t0_ = torch.randint(max(H - 1, W), T - KU - 1, (a.batch,), device=dev)
            im = imagine(m, e, t0_, KU)
            th = torch.exp(lth_ctx[e])
            s = S[e, t0_]
            zprev = Z[e, t0_]
            errs = []
            for j in range(KU):
                tj = t0_ + j
                ar = AR[e, tj]
                s = solver(s, ar, th).detach()
                sd_ = decode(zprev, im[:, j], ar)
                errs.append((((sd_ - s) / scale) ** 2).mean(-1) * MK[e, tj])
                zprev = im[:, j]
            aux = torch.stack(errs, 1).mean()
        loss = base + (a.weight * aux if a.loss != 'none' else 0)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.params(), 1.0)
        opt.step()
        if step % 500 == 0:
            hist_log.append({'step': step, 'base': float(base), 'aux': float(aux)})
            print(f'[aux] {a.loss} w={a.weight} step {step} base {float(base):.4f} aux {float(aux):.4f} '
                  f'({time.time() - t0:.0f}s)', flush=True)
    m.eval()

    # ---- evaluation
    starts = list(range(max(H - 1, W), T - 5, 4))

    def pred_err(model):
        e1, ek = [], []
        with torch.no_grad():
            for t_ in starts:
                tt = torch.arange(t_ - H + 1, t_ + 6, device=dev)
                zz = Z[va_e][:, tt]
                out = rollout(model, zz, A[va_e][:, tt], None, H - 1, 5)
                se = (out - zz[:, H:]).pow(2).mean(-1)
                e1.append(se[:, 0])
                ek.append(se.mean(1))
        return torch.stack(e1, 1).mean().item(), torch.stack(ek, 1).mean().item()

    def imagined_feats(model, eps_):
        """P2 pair features of 8-step imagined windows, several starts per episode."""
        fs, ths = [], []
        with torch.no_grad():
            for t_ in range(max(H - 1, W), T - KP - 1, 8):
                e_ = torch.as_tensor(eps_, device=dev)
                t0_ = torch.full((len(e_),), t_, device=dev)
                im = imagine(model, e_, t0_, KP)
                zseq = torch.cat([Z[e_, t0_][:, None], im], 1)
                aw = AR[e_][:, t_:t_ + KP]
                fs.append(pairs(zseq[:, :-1], aw, zseq[:, 1:]))
                ths.append(torch.tensor(np.log(np.asarray(F['theta'], np.float32))[eps_], device=dev))
        return torch.cat(fs), torch.cat(ths)

    def imagined_read(model):
        ftr, ltr = imagined_feats(model, tr_eps)
        fva, lva = imagined_feats(model, va_eps)
        mu_, sd_ = ftr.mean((0, 1)), ftr.std((0, 1)) + 1e-5
        torch.manual_seed(a.seed)
        mlp = nn.Sequential(nn.Linear(ftr.shape[-1], 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(),
                            nn.Linear(256, len(names))).to(dev)
        train_mlp(mlp, ((ftr - mu_) / sd_).mean(1), ltr, steps=a.probe_steps)
        with torch.no_grad():
            pr = mlp(((fva - mu_) / sd_).mean(1)).cpu().numpy()
            p2 = read(fva).cpu().numpy()
        return {'r2_log_theta_mlp': dict(zip(names, [float(x) for x in r2(pr, lva.cpu().numpy())])),
                'r2_log_theta_P2': dict(zip(names, [float(x) for x in r2(p2, lva.cpu().numpy())]))}

    orig = ThetaWM(wm, len(names)).to(dev).eval()
    o1, ok_ = pred_err(orig)
    f1, fk = pred_err(m)
    res = {'task': task, 'wm': a.wm, 'kind': wm.kind, 'loss': a.loss, 'weight': a.weight, 'seed': a.seed,
           'steps': a.steps, 'theta_names': names, 'train_log': hist_log,
           'original': {'err_1step': o1, 'err_5step': ok_, 'imagined': imagined_read(orig)},
           'trained': {'err_1step': f1, 'err_5step': fk, 'rel_1step': f1 / o1, 'rel_5step': fk / ok_,
                       'imagined': imagined_read(m)},
           'seconds': round(time.time() - t0, 1)}
    print(f"[aux] {task} {a.loss} w={a.weight}: rel 5-step {fk / ok_:.3f}; imagined R² "
          f"{res['original']['imagined']['r2_log_theta_mlp']} -> {res['trained']['imagined']['r2_log_theta_mlp']}",
          flush=True)
    if a.save_dir:
        os.makedirs(a.save_dir, exist_ok=True)
        torch.save({'state_dict': m.state_dict(), 'theta_names': names, 'mu': torch.zeros(len(names)),
                    'sd': torch.ones(len(names)), 'variant': f'aux_{a.loss}', 'wm': a.wm,
                    'lth_probe': lth_ctx.cpu().numpy(), 'seed': a.seed}, os.path.join(a.save_dir, 'control.pt'))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(f'[done] {a.out}')


if __name__ == '__main__':
    main()

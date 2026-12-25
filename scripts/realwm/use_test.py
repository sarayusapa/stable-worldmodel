"""R1: does the predictor USE the θ its latents carry? (causal / attribution tests)

True θ is used here for ANALYSIS only (the probe stays label-free). All
numbers are on held-out episodes. Works on any extract.py feature file; the
erasure and steering parts also need the world-model checkpoint (--wm) and
run for latents the predictor reads directly (LeWM, PLDM).

The predictor sees a short history: frames t-2..t (HISTORY=3) and their
action blocks. Call that input x. Its error at t is r = z[t+1] - zh[t].

A  availability   MLP: x -> log θ (R²). Is θ even recoverable from what the
                  predictor sees? Compared with a 9-frame window (the probe's
                  8 context transitions).
B  attribution    heads predict the predictor's error r:
                    g0(x), g1(x, log θ), g1s(x, θ of another episode)
                  r2_resid_given_x   = how much of r the predictor's OWN input
                                       explains (information it left unused)
                  theta_gain_resid   = 1 - mse(g1)/mse(g0): θ information
                                       missing from the prediction beyond x
                  theta_gain_shuffled  control, should be <= 0
                  the same for the true change d = z[t+1] - z[t]
                  (theta_gain_truth: how much θ matters for the next latent)
                  resid_share_of_theta_effect = (mse0_r - mse1_r) / (mse0_d - mse1_d):
                    the share of θ's effect on the next latent that is still
                    in the predictor's error. ~1: θ ignored; ~0: θ used.
C  erasure        LEACE (Belrose et al. 2023) removes all linearly
                  decodable log θ from the predictor's input history; the
                  frozen predictor is re-run. Compared with erasing a random
                  subspace of the same rank. If the error does not change
                  more than for the random subspace, the predictor did not
                  rely on (linearly encoded) θ.
D  steering       (exploratory) shift the history along the direction that
                  encodes log θ_j (1 std of θ_j) and measure how far the
                  prediction moves along the next frame's θ_j direction,
                  relative to how far the TRUE next latent moves per std of θ_j.
                  ~1: the predictor carries θ forward; ~0: it drops it.

Run: python scripts/realwm/use_test.py --feats feats/lewm_pendulum.npz \
        --wm ckpt/realwm/lewm_pendulum --out runs/realwm/use/lewm_pendulum_s0.json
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

from principle import boot  # noqa: E402

H = 3      # predictor history (wm_models.HISTORY)
LONG = 9   # probe window: 8 context transitions = 9 frames
NPC = 64   # latent PCA dims for the analysis heads (small: θ is per episode)


def mlp(d_in, d_out, h=128):
    return nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, h), nn.GELU(),
                         nn.Dropout(0.1), nn.Linear(h, d_out))


def fit_head(x_tr, y_tr, x_va, y_va, steps, seed, dev, groups=None):
    """Standardised small MLP regression with early stopping on held-out TRAIN
    EPISODES (groups = episode id per sample): θ is one value per episode, so
    without this the head memorises episodes. Returns per-sample val squared
    error (N,) and predictions."""
    torch.manual_seed(seed)
    if groups is None:
        groups = torch.arange(len(x_tr), device=x_tr.device)
    ug = torch.unique(groups)
    hold = ug[torch.randperm(len(ug), generator=torch.Generator().manual_seed(seed))[:max(1, len(ug) // 7)].to(ug.device)]
    is_hold = torch.isin(groups, hold)
    xf, yf, xh, yh = x_tr[~is_hold], y_tr[~is_hold], x_tr[is_hold], y_tr[is_hold]
    mx, sx = xf.mean(0), xf.std(0) + 1e-5
    my, sy = yf.mean(0), yf.std(0) + 1e-5
    net = mlp(x_tr.shape[1], y_tr.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)

    def pred(x):
        net.eval()
        with torch.no_grad():
            out = torch.cat([net((x[j:j + 4096] - mx) / sx) for j in range(0, len(x), 4096)]) * sy + my
        net.train()
        return out
    best, best_sd = float('inf'), None
    for it in range(steps):
        i = torch.randint(0, len(xf), (512,), device=dev)
        loss = (net((xf[i] - mx) / sx) - (yf[i] - my) / sy).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 200 == 199 or it == steps - 1:
            v = float(((pred(xh) - yh) / sy).pow(2).mean())
            if v < best:
                best, best_sd = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(best_sd)
    p = pred(x_va)
    return (p - y_va).pow(2).sum(1), p


def r2_cols(p, y):
    return [float(1 - ((p[:, j] - y[:, j]) ** 2).sum() / ((y[:, j] - y[:, j].mean()) ** 2).sum())
            for j in range(y.shape[1])]


def leace(X, Z, eps=1e-6):
    """LEACE eraser fitted on X (n,d), labels Z (n,k). Returns f(x) -> x'."""
    mu = X.mean(0)
    Xc, Zc = X - mu, Z - Z.mean(0)
    S = Xc.T @ Xc / len(X)
    lam, U = torch.linalg.eigh(S)
    lam = lam.clamp_min(eps * lam.max())
    W = U @ torch.diag(lam.rsqrt()) @ U.T
    Wp = U @ torch.diag(lam.sqrt()) @ U.T
    Q, _ = torch.linalg.qr(W @ (Xc.T @ Zc / len(X)))  # (d, k) orthonormal
    return mu, W, Wp, Q


def erase(x, mu, W, Wp, Q):
    v = (x - mu) @ W.T          # whitened
    return x - (v @ Q @ Q.T) @ Wp.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feats', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--wm', default=None, help='checkpoint dir: enables C (erasure) and D (steering)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=4000)
    args = ap.parse_args()
    t0 = time.time()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    F = dict(np.load(args.feats, allow_pickle=True))
    task, kind = str(F['task']), str(F['kind'])
    tr_eps, va_eps = np.asarray(F['train']), np.asarray(F['val'])
    E, T, D = F['z'].shape
    lth = torch.tensor(np.log(np.asarray(F['theta'], np.float32)), device=dev)  # (E, k)
    k = lth.shape[1]
    act = torch.tensor(np.asarray(F['action'], np.float32), device=dev)
    ti = torch.as_tensor(tr_eps, device=dev)
    act = (act - act[ti].mean((0, 1))) / (act[ti].std((0, 1)) + 1e-6)

    # ---- PCA of the latent (train frames) so wide latents fit small heads
    Zall = torch.tensor(np.asarray(F['z'], np.float32), device='cpu')
    ZH = torch.tensor(np.asarray(F['zh'], np.float32), device='cpu')
    sub = Zall[torch.as_tensor(tr_eps)].reshape(-1, D)
    sub = sub[torch.randperm(len(sub), generator=torch.Generator().manual_seed(0))[:20000]].to(dev)
    mu_z = sub.mean(0)
    npc = min(NPC, D)
    _, _, V = torch.pca_lowrank(sub - mu_z, q=npc, center=False)
    del sub

    def proj(x):  # (..., D) cpu -> (..., npc) dev
        return (x.to(dev) - mu_z) @ V

    Zp = torch.stack([proj(Zall[e]) for e in range(E)])                  # (E, T, npc)
    Rraw = Zall[:, 1:] - ZH                                              # predictor error
    Rp = torch.stack([(Rraw[e].to(dev)) @ V for e in range(E)])          # (E, T-1, npc)
    Dp = Zp[:, 1:] - Zp[:, :-1]                                          # true change
    resid_energy_in_pcs = float(Rp.pow(2).sum() / Rraw.pow(2).sum().to(dev))

    def samples(eps, win):
        """inputs over frames t-win+1..t (+ their action blocks), for t = LONG-1..T-2
        (same t range for both windows so results are comparable)."""
        X, R, Dd, TH, EP = [], [], [], [], []
        ts = torch.arange(LONG - 1, T - 1, device=dev)
        for e in eps:
            idx = ts[:, None] + torch.arange(-win + 1, 1, device=dev)[None]
            X.append(torch.cat([Zp[e][idx].flatten(1), act[e][idx].flatten(1)], 1))
            R.append(Rp[e][ts])
            Dd.append(Dp[e][ts])
            TH.append(lth[e].expand(len(ts), -1))
            EP.append(torch.full((len(ts),), int(e), device=dev))
        return torch.cat(X), torch.cat(R), torch.cat(Dd), torch.cat(TH), torch.cat(EP)

    out = {'version': 2, 'task': task, 'wm': kind, 'feats': args.feats, 'seed': args.seed,
           'theta_names': None, 'latent_dim': D, 'pcs': npc,
           'resid_energy_in_pcs': resid_energy_in_pcs}
    try:
        from dmc_physics import SOLVERS
        out['theta_names'] = list(SOLVERS[task].theta_names)
    except Exception:  # noqa: BLE001
        out['theta_names'] = [f'theta{j}' for j in range(k)]

    Xtr3, Rtr, Dtr, THtr, EPtr = samples(tr_eps, H)
    Xva3, Rva, Dva, THva, EPva = samples(va_eps, H)
    Xtr9, *_ = samples(tr_eps, LONG)
    Xva9, *_ = samples(va_eps, LONG)
    s = args.seed

    # ---- A availability
    _, p3 = fit_head(Xtr3, THtr, Xva3, THva, args.steps, s, dev, EPtr)
    _, p9 = fit_head(Xtr9, THtr, Xva9, THva, args.steps, s, dev, EPtr)
    out['A_availability_r2'] = {'predictor_window_3f': r2_cols(p3, THva),
                                'probe_window_9f': r2_cols(p9, THva)}
    print('[A]', json.dumps(out['A_availability_r2']), flush=True)

    # ---- B attribution
    # θ of another episode (episode-level permutation) for the shuffled control
    def shuffled(THx, EPx, eps):
        perm = {int(a): int(b) for a, b in zip(eps, np.roll(eps, 1))}
        return torch.stack([lth[perm[int(e)]] for e in EPx.tolist()]) if len(EPx) else THx

    THtr_s, THva_s = shuffled(THtr, EPtr, tr_eps), shuffled(THva, EPva, va_eps)
    B = {}
    for name, ytr, yva in (('resid', Rtr, Rva), ('truth', Dtr, Dva)):
        e0, _ = fit_head(Xtr3, ytr, Xva3, yva, args.steps, s, dev, EPtr)
        e1, _ = fit_head(torch.cat([Xtr3, THtr], 1), ytr, torch.cat([Xva3, THva], 1), yva,
                         args.steps, s, dev, EPtr)
        es, _ = fit_head(torch.cat([Xtr3, THtr_s], 1), ytr, torch.cat([Xva3, THva_s], 1), yva,
                         args.steps, s, dev, EPtr)
        var = (yva - yva.mean(0)).pow(2).sum(1).mean()
        B[name] = {'mse_x': float(e0.mean()), 'mse_x_theta': float(e1.mean()),
                   'mse_x_theta_shuffled': float(es.mean()), 'var': float(var),
                   'mean_sq': float(yva.pow(2).sum(1).mean()),
                   'r2_given_x': float(1 - e0.mean() / var),
                   'theta_gain': float(1 - e1.mean() / e0.mean()),
                   'theta_gain_shuffled': float(1 - es.mean() / e0.mean()),
                   'theta_gain_ci': boot((e0 - e1).cpu().numpy())}
    eff_r = B['resid']['mse_x'] - B['resid']['mse_x_theta']
    eff_d = B['truth']['mse_x'] - B['truth']['mse_x_theta']
    out['B_attribution'] = B
    out['B_resid_share_of_theta_effect'] = float(eff_r / eff_d) if eff_d > 0 else None
    print('[B]', json.dumps({n: {kk: round(v, 4) for kk, v in b.items() if isinstance(v, float)}
                             for n, b in B.items()}),
          'share', out['B_resid_share_of_theta_effect'], flush=True)

    # ---- C erasure, D steering: need the frozen predictor on raw latents
    if args.wm:
        import wm_models
        wm = wm_models.load(args.wm).to(dev).eval()
        if wm.kind not in ('lewm', 'pldm'):
            out['C_D_skipped'] = f'kind {wm.kind}: feature file holds pooled latents, predictor needs tokens'
        else:
            meta = json.load(open(os.path.join(args.wm, 'meta.json')))
            an = torch.tensor((np.asarray(F['action'], np.float32) - np.array(meta['action_mean'], np.float32))
                              / np.array(meta['action_std'], np.float32), device=dev)
            Zd = Zall.to(dev)
            Sd = torch.tensor(np.asarray(F['state'], np.float32), device=dev)
            ts = torch.arange(LONG - 1, T - 1, device=dev)

            def hist(eps):
                e = torch.as_tensor(eps, device=dev)[:, None]
                idx = ts[None, :, None] + torch.arange(-H + 1, 1, device=dev)[None, None]
                zz = Zd[e[..., None], idx]                    # (n, nt, H, D)
                aa = an[e[..., None], idx]
                tgt = Zd[e, ts[None] + 1]                     # (n, nt, D)
                th = lth[torch.as_tensor(eps, device=dev)][:, None].expand(-1, len(ts), -1)
                ep = e.expand(-1, len(ts))
                hist.state = Sd[e, ts[None]].flatten(0, 1)   # current state s_t (confound check)
                return zz.flatten(0, 1), aa.flatten(0, 1), tgt.flatten(0, 1), th.flatten(0, 1), ep.flatten()

            ztr, _, _, thtr, eptr = hist(tr_eps)
            st_tr = hist.state
            zva, ava, tva, thva, _ = hist(va_eps)
            st_va = hist.state

            def predict(zh):
                with torch.no_grad():
                    return torch.cat([wm._step(zh[i:i + 2048], ava[i:i + 2048])
                                      for i in range(0, len(zh), 2048)]).float()

            def err(p):
                return (p - tva).pow(2).sum(1)

            flat_tr, flat_va = ztr.flatten(1), zva.flatten(1)  # whole history as one vector
            mu, Wm, Wp, Q = leace(flat_tr, thtr)
            g = torch.Generator(device='cpu').manual_seed(s)
            Qr, _ = torch.linalg.qr(torch.randn(Q.shape, generator=g).to(dev))
            er_t = erase(flat_va, mu, Wm, Wp, Q).view_as(zva)
            er_r = erase(flat_va, mu, Wm, Wp, Qr).view_as(zva)
            p0, pt, pr = predict(zva), predict(er_t), predict(er_r)
            e0, et, er = err(p0), err(pt), err(pr)
            # sanity: is θ still decodable after erasure? (linear ridge and the MLP head)
            n_tr = len(flat_tr)
            sel = torch.randperm(n_tr, generator=torch.Generator().manual_seed(1))[:min(n_tr, 30000)].to(dev)
            ftr_er = erase(flat_tr[sel], mu, Wm, Wp, Q)
            _, pm0 = fit_head(flat_tr[sel], thtr[sel], flat_va, thva, args.steps, s, dev, eptr[sel])
            _, pm1 = fit_head(ftr_er, thtr[sel], er_t.flatten(1), thva, args.steps, s, dev, eptr[sel])

            def ridge(xa, ya, xb, yb, lam=1.0):
                m, sd = xa.mean(0), xa.std(0) + 1e-5
                xa, xb = (xa - m) / sd, (xb - m) / sd
                A = xa.T @ xa + lam * len(xa) * 1e-3 * torch.eye(xa.shape[1], device=dev)
                w = torch.linalg.solve(A, xa.T @ (ya - ya.mean(0)))
                return r2_cols(xb @ w + ya.mean(0), yb)
            out['C_erasure'] = {
                'rank': int(Q.shape[1]),
                'pred_err_original': float(e0.mean()),
                'pred_err_theta_erased': float(et.mean()),
                'pred_err_random_erased': float(er.mean()),
                'rel_theta_erased': float(et.mean() / e0.mean()),
                'rel_random_erased': float(er.mean() / e0.mean()),
                'theta_minus_random': boot((et - er).cpu().numpy()),
                'pred_shift_theta_erased': float((pt - p0).pow(2).sum(1).mean()),
                'pred_shift_random_erased': float((pr - p0).pow(2).sum(1).mean()),
                'linear_r2_before': ridge(flat_tr[sel], thtr[sel], flat_va, thva),
                'linear_r2_after': ridge(ftr_er, thtr[sel], er_t.flatten(1), thva),
                'mlp_r2_before': r2_cols(pm0, thva),
                'mlp_r2_after': r2_cols(pm1, thva),
                # confound check: erasing θ directions must not erase the STATE
                'state_linear_r2_before': ridge(flat_tr[sel], st_tr[sel], flat_va, st_va),
                'state_linear_r2_after': ridge(ftr_er, st_tr[sel], er_t.flatten(1), st_va)}
            print('[C]', json.dumps({kk: v for kk, v in out['C_erasure'].items()
                                     if not isinstance(v, dict)}), flush=True)

            # D steering: encoding directions (regression of latent on standardised log θ)
            def enc_dirs(X, TH):
                Xc, Tc = X - X.mean(0), (TH - TH.mean(0)) / (TH.std(0) + 1e-6)
                return torch.linalg.lstsq(Tc, Xc).solution        # (k, d): latent shift per std
            Bh = enc_dirs(flat_tr, thtr)                              # history directions
            zn_tr = hist(tr_eps)[2]
            Bn = enc_dirs(zn_tr, thtr)                                # next-frame directions
            steer = {}
            for j, nm in enumerate(out['theta_names']):
                ps = predict((flat_va + Bh[j]).view_as(zva))
                dp = (ps - p0).mean(0)
                u = Bn[j] / Bn[j].norm()
                steer[nm] = {'pred_move_along_next_dir': float(dp @ u),
                             'true_move_per_std': float(Bn[j].norm()),
                             'ratio': float((dp @ u) / Bn[j].norm()),
                             'history_shift_norm': float(Bh[j].norm())}
            # D control (random directions, as mINT's random-head controls): how much of a
            # history shift survives into the prediction, for the θ direction vs random
            # directions of the same size inside the data's top-64 PC subspace.
            # carry = (pred shift . per-frame shift) / |per-frame shift|^2: 1 kept, 0 dropped.
            def carry(shift):
                ps_ = predict((flat_va + shift).view_as(zva))
                f = shift.view(zva.shape[1], -1).mean(0)
                return float(((ps_ - p0).mean(0) @ f) / (f @ f))
            Xc = flat_tr - flat_tr.mean(0)
            pcs = torch.linalg.svd(Xc[torch.randperm(len(Xc), device=Xc.device)[:4000]].float(),
                                   full_matrices=False)[2][:64]
            g = torch.Generator(device='cpu').manual_seed(args.seed)
            for j, nm in enumerate(out['theta_names']):
                rc = []
                for _ in range(20):
                    r = torch.randn(64, generator=g).to(pcs.device) @ pcs
                    rc.append(carry(r / r.norm() * Bh[j].norm()))
                steer[nm]['carry_theta'] = carry(Bh[j])
                steer[nm]['carry_random_mean'] = float(np.mean(rc))
                steer[nm]['carry_random_sd'] = float(np.std(rc))
            out['D_steering'] = steer
            out['version'] = 3
            print('[D]', json.dumps(steer), flush=True)

    out['seconds'] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, 'w'), indent=1)
    print(f'[done] {args.out} ({out["seconds"]}s)')


if __name__ == '__main__':
    main()

"""Fix for "world models see θ but don't use it": give the predictor θ as input.

E3 showed LeWM's predictor ignores θ on Pendulum / CartPole (it predicts
average physics), although the probe reads θ from the latent. Here the
frozen-encoder LeWM predictor is fine-tuned on cached latents with an extra
input: θ, added to the action embedding through a zero-initialised MLP (so
training starts from the original model). Variants, same steps and data:
  control  no θ (isolates the effect of extra training)
  probe    θ from our label-free probe, read from each episode's first window
           (steps 0..15); predictions are graded only after that (no peeking)
  oracle   the true θ (ceiling)
Graded on held-out episodes:
  1-step and 5-step (autoregressive) latent prediction error,
  the same with θ taken from ANOTHER episode (if error rises, the predictor
  now uses θ), all relative to the untouched LeWM.

  python scripts/realwm/theta_cond.py --wm ckpt/realwm/lewm_pendulum \
      --feats feats/lewm_pendulum.npz --out runs/realwm/tc/lewm_pendulum_s0.json
"""

import argparse
import copy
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
from principle import W, boot, standardize, to_t, windows  # noqa: E402

H = wm_models.HISTORY


class ThetaWM(nn.Module):
    """World-model predictor + θ added to the action embedding (zero-initialised).
    LeWM / PLDM: 192-d action embedding. Patch-token models (DINO-WM, V-JEPA 2,
    supervised ViT): θ is added to the per-frame action embedding that is
    concatenated to every patch, as in RealWM._step."""

    def __init__(self, wm, n_theta):
        super().__init__()
        self.patch = wm.kind not in ('lewm', 'pldm')
        if self.patch:  # copy predictor + action encoder only (not the big frozen encoder)
            enc, wm.m.backbone = wm.m.backbone, None
            self.m = copy.deepcopy(wm.m)
            wm.m.backbone = enc
            self.pix_dim = wm.pix_dim
            with torch.no_grad():
                d = self.m.extra_encoders['action'](
                    torch.zeros(1, 1, wm.act_in, device=next(self.m.parameters()).device)).shape[-1]
        else:
            self.m = copy.deepcopy(wm.m)
            d = 192
        self.th = nn.Sequential(nn.Linear(n_theta, 64), nn.GELU(), nn.Linear(64, d))
        nn.init.zeros_(self.th[-1].weight)
        nn.init.zeros_(self.th[-1].bias)

    def step(self, z, a, lt):
        """z (B,h,D) or (B,h,P,D) history, a (B,h,A), lt (B,n) log θ or None -> next latent."""
        if self.patch:
            ae = self.m.extra_encoders['action'](a.float())
            if lt is not None:
                ae = ae + self.th(lt)[:, None]
            ae = ae.unsqueeze(2).expand(-1, -1, z.shape[2], -1)
            return self.m.predict(torch.cat([z, ae.to(z.dtype)], -1))[:, -1, :, :self.pix_dim]
        ae = self.m.action_encoder(a)
        if lt is not None:
            ae = ae + self.th(lt)[:, None]
        return self.m.predict(z, ae)[:, -1]

    def params(self):
        if self.patch:
            return list(self.m.predictor.parameters()) + list(self.m.extra_encoders.parameters()) \
                + list(self.th.parameters())
        return list(self.m.predictor.parameters()) + list(self.m.action_encoder.parameters()) \
            + list(self.m.pred_proj.parameters()) + list(self.th.parameters())


def ensure_cache(wm, wm_dir, data, dev):
    """Per-frame patch latents, saved as zcache.pt (the format train_wm.py
    writes and extract.py reuses). Encodes every frame once if missing."""
    import h5py
    zc_path = os.path.join(wm_dir, 'zcache.pt')
    if os.path.exists(zc_path):
        return torch.load(zc_path)
    with h5py.File(data) as f:
        pix = f['pixels']
        zs = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for i in range(0, len(pix), 512):
                zs.append(wm.encode(torch.from_numpy(pix[i:i + 512])[None].to(dev))[0].half().cpu())
    zc = torch.cat(zs)
    torch.save(zc, zc_path)
    return zc


def full_latents(wm, wm_dir, data, E, T, dev):
    """Per-patch latents (E, T, P, D) fp16 on CPU for patch-token models."""
    import h5py
    zc = ensure_cache(wm, wm_dir, data, dev)
    with h5py.File(data) as f:
        O = f['ep_offset'][:]
    if len(zc) == E * T and np.array_equal(O[:E], np.arange(E) * T):  # contiguous: a view, no 2nd copy
        return zc.view(E, T, *zc.shape[1:])
    return torch.stack([zc[int(O[e]):int(O[e]) + T] for e in range(E)])


def rollout(model, z, a, lt, t0, k):
    """Predict z[t0+1 .. t0+k] from true history up to t0, feeding predictions back."""
    hist = list(z[:, max(0, t0 - H + 1):t0 + 1].unbind(1))
    outs = []
    for j in range(k):
        t = t0 + j
        zh = torch.stack(hist[-H:], 1)
        ah = a[:, max(0, t - len(hist[-H:]) + 1):t + 1]
        nxt = model.step(zh, ah, lt)
        outs.append(nxt)
        hist.append(nxt)
    return torch.stack(outs, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wm', required=True)
    ap.add_argument('--feats', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--cache-only', action='store_true',
                    help='patch-token models: just write zcache.pt (needs --data) and exit')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=6000)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--accum', type=int, default=1, help='split each batch into this many micro-batches')
    ap.add_argument('--eval-chunk', type=int, default=100000, help='episodes per evaluation chunk')
    ap.add_argument('--probe-steps', type=int, default=3000)
    ap.add_argument('--horizon', type=int, default=5)
    ap.add_argument('--data', default=None, help='h5 (patch-token models; default: meta data path)')
    ap.add_argument('--save-dir', default=None,
                    help='save each fine-tuned predictor (+ θ normalisation) here, for fan.py')
    a = ap.parse_args()
    t0 = time.time()
    if a.cache_only:
        wm0 = wm_models.load(a.wm).to(torch.device('cuda')).eval()
        zc = ensure_cache(wm0, a.wm, a.data, torch.device('cuda'))
        print(f'[tc] cache {tuple(zc.shape)} in {a.wm} ({time.time() - t0:.0f}s)')
        return
    assert a.feats and a.out, '--feats and --out are required'
    torch.manual_seed(a.seed)
    dev = torch.device('cuda')
    F = dict(np.load(a.feats, allow_pickle=True))
    task = str(F['task'])
    solver = SOLVERS[task]().to(dev)
    names = list(solver.theta_names)
    tr_eps, va_eps = np.asarray(F['train']), np.asarray(F['val'])

    # 1) label-free probe -> θ per episode (mean over that episode's windows)
    cpu = torch.device('cpu')  # build the probe inputs on the CPU (wide patch-model feats)
    Tr = to_t(windows(F, tr_eps, stride=4), cpu)
    allw = windows(F, np.arange(len(F['state'])), stride=8)
    first = np.zeros(len(allw['ep']), bool)  # θ from each episode's FIRST window only
    for e in np.unique(allw['ep']):
        first[np.where(allw['ep'] == e)[0][0]] = True
    allw = {k: v[first] for k, v in allw.items()}
    Al = to_t(allw, cpu)
    scale = (Tr['sn'] - Tr['s']).reshape(-1, Tr['s'].shape[-1]).std(0).clamp_min(1e-6).to(dev)
    x_tr, x_al = standardize(paired(Tr), paired(Al))
    x_tr, x_al = x_tr.to(dev), x_al.to(dev)
    Tr = {k: Tr[k].to(dev) for k in ('s', 'a', 'sn', 'mask')}
    probe = train_probe(solver, x_tr, Tr, scale, a.probe_steps, a.seed,
                        solver.raw_for(solver.theta_nominal))
    with torch.no_grad():
        th_w = torch.cat([solver.bound(probe(x_al[i:i + 512].float())) for i in range(0, len(x_al), 512)])
    E = len(F['state'])
    lth_probe = np.zeros((E, len(names)), np.float32)
    for e in range(E):
        lth_probe[e] = np.log(th_w[torch.from_numpy(allw['ep'] == e).to(dev)].cpu().numpy()).mean(0)
    lth_true = np.log(np.asarray(F['theta'], np.float32))
    del Tr, Al, x_tr, x_al
    torch.cuda.empty_cache()

    # 2) data: cached latents + normalised actions
    wm = wm_models.load(a.wm).to(dev).eval()
    meta = json.load(open(os.path.join(a.wm, 'meta.json')))
    act = np.asarray(F['action'], np.float32)
    act = (act - np.array(meta['action_mean'], np.float32)) / np.array(meta['action_std'], np.float32)
    if wm.kind in ('lewm', 'pldm'):
        Z = torch.tensor(np.asarray(F['z'], np.float32), device=dev)
    else:  # patch tokens: too big for the GPU, gather batches from CPU
        Z = full_latents(wm, a.wm, a.data or meta['data'], len(F['z']), F['z'].shape[1], dev)
        print(f'[tc] full latents {tuple(Z.shape)} ({time.time() - t0:.0f}s)', flush=True)
    zget = lambda e, t: Z[e.to(Z.device), t.to(Z.device)].to(dev).float()  # noqa: E731
    A = torch.tensor(act, device=dev)
    T = Z.shape[1]
    LP = torch.tensor(lth_probe, device=dev)
    LT = torch.tensor(lth_true, device=dev)
    mu, sd = LT[torch.as_tensor(tr_eps, device=dev)].mean(0), LT.std(0) + 1e-6  # input scaling
    norm = lambda x: (x - mu) / sd  # noqa: E731

    tr_e = torch.as_tensor(tr_eps, device=dev)
    va_e = torch.as_tensor(va_eps, device=dev)

    def train(variant):
        torch.manual_seed(a.seed)
        m = ThetaWM(wm, len(names)).to(dev)
        opt = torch.optim.AdamW(m.params(), lr=a.lr, weight_decay=1e-3)
        m.train()
        for step in range(a.steps):
            if step % 500 == 0:
                print(f'[tc] {variant} step {step} ({time.time() - t0:.0f}s)', flush=True)
            opt.zero_grad()
            mb = a.batch // a.accum  # micro-batches (same effective batch, less GPU memory)
            for _ in range(a.accum):
                e = tr_e[torch.randint(len(tr_e), (mb,), device=dev)]
                t = torch.randint(H - 1, T - 1, (mb,), device=dev)
                idx = t[:, None] + torch.arange(-H + 1, 1, device=dev)[None]
                zh = zget(e[:, None], idx)
                ah = A[e[:, None], idx]
                lt = None if variant == 'control' else norm((LP if variant == 'probe' else LT)[e])
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=m.patch):  # patch tokens: bf16
                    pred = m.step(zh, ah, lt)
                loss = (pred.float() - zget(e, t + 1)).pow(2).mean() / a.accum
                loss.backward()
            torch.nn.utils.clip_grad_norm_(m.params(), 1.0)
            opt.step()
        return m.eval()

    # θ came from steps 0..W-1 of each episode: grade predictions only after that
    starts = list(range(max(H - 1, W), T - a.horizon, 4))

    def evaluate(m, variant, shuffle=False):
        errs1, errsk = [], []
        perm = torch.roll(va_e, 1)
        with torch.no_grad():
            for t in starts:
                src = perm if shuffle else va_e
                lt_all = None if variant in ('control', 'original') else norm((LP if variant == 'probe' else LT)[src])
                tt = torch.arange(max(0, t - H + 1), t + 1 + a.horizon, device=dev)
                ses = []
                for c in range(0, len(va_e), a.eval_chunk):  # chunks of episodes (GPU memory)
                    ve = va_e[c:c + a.eval_chunk]
                    lt = None if lt_all is None else lt_all[c:c + a.eval_chunk]
                    zz = zget(ve[:, None], tt[None])  # only the frames this rollout needs
                    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=m.patch):
                        pred = rollout(m, zz, A[ve][:, tt], lt, t - int(tt[0]), a.horizon).float()
                    tgt = zz[:, t - int(tt[0]) + 1:]
                    ses.append((pred - tgt).pow(2).flatten(2).mean(-1))  # (n_ep, horizon)
                se = torch.cat(ses)
                errs1.append(se[:, 0])
                errsk.append(se.mean(1))
        return torch.stack(errs1, 1).mean(1).cpu(), torch.stack(errsk, 1).mean(1).cpu()  # per episode

    orig = ThetaWM(wm, len(names)).to(dev).eval()  # zero-init θ branch = untouched LeWM
    res = {'task': task, 'wm': a.wm, 'seed': a.seed, 'theta_names': names, 'steps': a.steps,
           'horizon': a.horizon,
           'probe_r2_log_theta_val': dict(zip(names, [
               float(1 - ((lth_probe[va_eps, i] - lth_true[va_eps, i]) ** 2).sum()
                     / ((lth_true[va_eps, i] - lth_true[va_eps, i].mean()) ** 2).sum())
               for i in range(len(names))]))}
    e1_o, ek_o = evaluate(orig, 'original')
    res['original'] = {'err_1step': float(e1_o.mean()), 'err_k': float(ek_o.mean())}
    base1, basek = None, None
    for v in ['control', 'probe', 'oracle']:
        m = train(v)
        e1, ek = evaluate(m, v)
        r = {'err_1step': float(e1.mean()), 'err_k': float(ek.mean()),
             'rel_1step_vs_original': float(e1.mean() / e1_o.mean()),
             'rel_k_vs_original': float(ek.mean() / ek_o.mean())}
        if v == 'control':
            base1, basek = e1, ek
        else:
            s1, sk = evaluate(m, v, shuffle=True)
            r['err_1step_theta_from_other_episode'] = float(s1.mean())
            r['err_k_theta_from_other_episode'] = float(sk.mean())
            r['control_minus_this_1step'] = boot(base1 - e1)
            r['control_minus_this_k'] = boot(basek - ek)
            r['uses_theta_k'] = boot(sk - ek)  # >0: wrong θ hurts => predictor uses θ
        res[v] = r
        if a.save_dir:
            os.makedirs(a.save_dir, exist_ok=True)
            torch.save({'state_dict': m.state_dict(), 'theta_names': names,
                        'mu': mu.cpu(), 'sd': sd.cpu(), 'variant': v, 'wm': a.wm,
                        'lth_probe': lth_probe, 'seed': a.seed},
                       os.path.join(a.save_dir, f'{v}.pt'))
        print(v, json.dumps({k: (round(x, 5) if isinstance(x, float) else x) for k, x in r.items()
                             if not isinstance(x, dict)}), flush=True)
    res['seconds'] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()

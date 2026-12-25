"""Real video: does θ read from the start of a clip help predict the rest? (PhysVid friction, test3)

The sim θ-fix (scripts/realwm/theta_cond.py) on real video. Each world model's frozen encoder
turns a real clip (a pushed object sliding to a stop) into 8 time steps of 4 spatial tokens. A
small latent predictor learns z_{t+1} from (z_{t-1}, z_t), and gets θ (zero-initialised) or not:
  none     no θ
  probe    k from our label-free probe (physvid_real.py) on the FIRST 3 time steps only
  track    k fitted to the clip's whole tracked speed curve (uses the future: ceiling)
Graded on held-out real clips: rollout from step 2, predict steps 3..7 (the slide), latent error.
Also: probe θ from a different clip at test time (does the predictor use θ?).
No labels anywhere: θ comes from the equation s_{t+1} = s_t - k on OpenCV tracks.

  python scripts/bench/physvid_tc.py feats --root /workspace/bench/physvid --model vjepa2_l \
      --out feats/physvid_real/tc_vjepa2_l.pt
  python scripts/bench/physvid_tc.py eval --feats feats/physvid_real/tc_vjepa2_l.pt \
      --tracks feats/physvid_real/friction_tracks.json --seed 0 --out runs/bench/physvid_tc/vjepa2_l_s0.json
"""

import argparse
import copy
import glob
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from physvid import MEAN, STD, VJEPA2_HF, Attn, _frames, encoder  # noqa: E402
from physvid_real import moving_pairs  # noqa: E402

T_STEPS, CTX, PROBE_STEPS = 8, 2, 3  # time steps per clip, predictor context, steps the probe sees


class WindowClips(torch.utils.data.Dataset):
    """16 frames evenly over frames 0..window-1 of each clip (fixed window: no look at when it stops)."""

    def __init__(self, paths, window):
        self.paths, self.window = paths, window

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            fr = _frames(self.paths[i])
            idx = np.linspace(0, min(self.window, len(fr)) - 1, 16).round().astype(int)
            x = torch.from_numpy(np.stack([fr[j] for j in idx])).permute(0, 3, 1, 2)
            x = F.interpolate(x.float(), size=(256, 256), mode='bilinear', align_corners=False)
            return x / 255.0, i
        except Exception:
            return torch.zeros(16, 3, 256, 256), -1


def all_videos(root):
    vids = sorted(glob.glob(f'{root}/video_zips/friction_*/7.18_friction_test3*/**/*_rgb.mp4', recursive=True))
    return [v for v in vids if '_train/' in v], [v for v in vids if '_test/' in v]


def frame_encoder(model, dev):
    """(B, 16, 3, 256, 256) ImageNet-normalised -> (B, 8, 4, D)."""
    if model in VJEPA2_HF or model == 'dinov2_s':
        f, _ = encoder(model, dev)

        def g(x):
            h = f(x)
            B, N, D = h.shape
            h = h.reshape(B, N // 4, 4, D)
            return h if h.shape[1] == T_STEPS else h.reshape(B, T_STEPS, -1, 4, D).mean(2)
        return g
    if model == 'supvit_b':
        from transformers import ViTModel
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'realwm'))
        from wm_models import SUPVIT_HF
        m = ViTModel.from_pretrained(SUPVIT_HF, add_pooling_layer=False).to(dev).eval()
        mean, std = MEAN.to(dev)[0], STD.to(dev)[0]

        def g(x):
            B, T = x.shape[:2]
            xi = x.flatten(0, 1) * std + mean
            xi = (F.interpolate(xi, size=224, mode='bilinear', align_corners=False) - 0.5) / 0.5
            h = m(pixel_values=xi).last_hidden_state[:, 1:]
            gr = int(h.shape[1] ** 0.5)
            h = F.adaptive_avg_pool2d(h.reshape(B * T, gr, gr, -1).permute(0, 3, 1, 2).float(), 2)
            h = h.flatten(2).transpose(1, 2).reshape(B, T, 4, -1)
            return h.reshape(B, T_STEPS, -1, 4, h.shape[-1]).mean(2)
        return g
    if model.startswith('wm:'):  # one of our trained world models' encoders (sim-trained: LeWM, PLDM)
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'realwm'))
        import wm_models
        wm = wm_models.load(model[3:]).to(dev).eval()
        mean, std = MEAN.to(dev), STD.to(dev)

        def g(x):  # back to uint8 frames, then the model's own encode(): (B, 16, 192) -> (B, 8, 1, 192)
            B, T = x.shape[:2]
            px = ((x * std + mean).clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 1, 3, 4, 2)
            with torch.no_grad():
                z = wm.encode(px).float()
            z = z.reshape(B, T, -1) if z.dim() == 3 else z.flatten(2)
            return z.reshape(B, T_STEPS, -1, z.shape[-1]).mean(2)[:, :, None]
        return g
    if model.startswith('dreamer:'):  # Dreamer's observation encoder (CNN, 64x64; no actions in real video)
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'realwm'))
        from dreamer_wm import RSSM
        ck = model[len('dreamer:'):]
        meta = json.load(open(os.path.join(ck, 'meta.json')))
        rssm = RSSM(len(meta['action_mean'])).to(dev).eval()
        rssm.load_state_dict(torch.load(os.path.join(ck, 'weights.pt'), map_location='cpu'))
        mean, std = MEAN.to(dev)[0], STD.to(dev)[0]

        def g(x):  # (B, 16, 1024) -> (B, 8, 1, 1024)
            B, T = x.shape[:2]
            xi = F.interpolate((x.flatten(0, 1) * std + mean).clamp(0, 1), size=64, mode='bilinear',
                               align_corners=False, antialias=True) - 0.5
            with torch.no_grad():
                z = rssm.enc(xi.float()).view(B, T, -1)
            return z.reshape(B, T_STEPS, -1, z.shape[-1]).mean(2)[:, :, None]
        return g
    if model == 'pixels':
        def g(x):  # 2x2 grid of 8x8 colour thumbnails per frame
            B, T = x.shape[:2]
            h = F.adaptive_avg_pool2d(x.flatten(0, 1), 16)  # (BT, 3, 16, 16)
            h = h.reshape(B * T, 3, 2, 8, 2, 8).permute(0, 2, 4, 1, 3, 5).reshape(B, T, 4, 192)
            return h.reshape(B, T_STEPS, -1, 4, 192).mean(2)
        return g
    raise KeyError(model)


def cmd_feats(a):
    dev = torch.device('cuda')
    g = frame_encoder(a.model, dev)
    out = {'model': a.model, 'window': a.window}
    for name, paths in zip(['train', 'test'], all_videos(a.root)):
        dl = torch.utils.data.DataLoader(WindowClips(paths, a.window), batch_size=a.batch, num_workers=a.workers)
        Z, keep = [], []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for x, i in dl:
                Z.append(g(((x - MEAN) / STD).to(dev)).float().half().cpu())
                keep.append(i)
        Z, keep = torch.cat(Z), torch.cat(keep)
        ok = keep >= 0
        out[name] = {'z': Z[ok], 'names': [os.path.basename(paths[i])[:-len('_rgb.mp4')] for i in keep[ok].tolist()]}
        print(f'[pvtc] {a.model} {name}: {int(ok.sum())}/{len(paths)} {tuple(Z.shape)}', flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(out, a.out)


class Pred(nn.Module):
    """(B, CTX, d) history (+ θ) -> next (B, d), residual on the last step; θ branch zero-init."""

    def __init__(self, d, h=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(CTX * d, h), nn.GELU(), nn.Linear(h, h), nn.GELU())
        self.out = nn.Linear(h, d)
        nn.init.zeros_(self.out.weight)  # start as persistence (copy the last step)
        nn.init.zeros_(self.out.bias)
        self.th = nn.Sequential(nn.Linear(1, 64), nn.GELU(), nn.Linear(64, h))
        nn.init.zeros_(self.th[-1].weight)
        nn.init.zeros_(self.th[-1].bias)

    def forward(self, zh, lt=None):
        x = self.net[0](zh.flatten(1))
        if lt is not None:
            x = x + self.th(lt[:, None])
        return zh[:, -1] + self.out(self.net[1:](x))


def boot(d, n=2000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {'mean': float(d.mean()), 'lo': float(lo), 'hi': float(hi), 'sig': bool(lo > 0 or hi < 0)}


def cmd_eval(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    F_ = torch.load(a.feats)
    tracks = json.load(open(a.tracks))
    peak = np.median([max(t['speed']) for t in tracks.values() if t['speed']])
    thr = 0.05 * peak
    st = {n: p for n, t in tracks.items() if (p := moving_pairs(t['speed'], thr)) is not None}

    tr, te = F_['train'], F_['test']
    if a.split == 'random':  # held-out clips of the same objects: pool both sets, split 50/50 by seed
        z = torch.cat([tr['z'], te['z']])
        names = tr['names'] + te['names']
        pr = torch.randperm(len(z), generator=torch.Generator().manual_seed(1000 + a.seed))
        h = len(z) // 2
        tr = {'z': z[pr[:h]], 'names': [names[i] for i in pr[:h].tolist()]}
        te = {'z': z[pr[h:]], 'names': [names[i] for i in pr[h:].tolist()]}
    Ztr, Zte = tr['z'].float(), te['z'].float()  # (N, 8, 4, D)
    zm = Ztr.mean((0, 1), keepdim=True)
    zs = Ztr.std((0, 1), keepdim=True) + 1e-6
    Ztr, Zte = (Ztr - zm) / zs, (Zte - zm) / zs

    # ---- 1) label-free probe on the first PROBE_STEPS time steps (as physvid_real.py)
    idx = [i for i, n in enumerate(tr['names']) if n in st]
    Xp = Ztr[idx, :PROBE_STEPS].flatten(1, 2).to(dev)  # tokens of the early steps
    L = max(len(st[tr['names'][i]][0]) for i in idx)
    A, B, M = (torch.zeros(len(idx), L, device=dev) for _ in range(3))
    for j, i in enumerate(idx):
        x, y = st[tr['names'][i]]
        A[j, :len(x)], B[j, :len(y)], M[j, :len(x)] = torch.tensor(x), torch.tensor(y), 1
    k0 = abs(float(((A - B) * M).sum() / M.sum())) or 1e-4

    def eq_loss(th, a_, b_, m_):
        return (((a_ - th[:, None] - b_) / k0) ** 2 * m_).sum() / m_.sum()

    perm = torch.randperm(len(Xp), device=dev)
    nv = max(2, len(Xp) // 5)
    va, trn = perm[:nv], perm[nv:]
    best, best_sd = 1e18, None
    for lr in [1e-3, 3e-4, 1e-4]:
        torch.manual_seed(a.seed)
        net = Attn(Xp.shape[-1]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
        for step in range(a.probe_steps):
            b = trn[torch.randint(len(trn), (min(64, len(trn)),), device=dev)]
            loss = eq_loss(k0 * torch.exp(net(Xp[b])), A[b], B[b], M[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 100 == 99:
                with torch.no_grad():
                    vl = eq_loss(k0 * torch.exp(net(Xp[va])), A[va], B[va], M[va]).item()
                if vl < best:
                    best, best_sd = vl, {k: v.clone() for k, v in net.state_dict().items()}
    net = Attn(Xp.shape[-1]).to(dev)
    net.load_state_dict(best_sd)
    with torch.no_grad():
        kp_tr = (k0 * torch.exp(net(Ztr[:, :PROBE_STEPS].flatten(1, 2).to(dev)))).cpu().numpy()
        kp_te = (k0 * torch.exp(net(Zte[:, :PROBE_STEPS].flatten(1, 2).to(dev)))).cpu().numpy()

    def k_track(names):  # k fitted to the whole track (ceiling); default k if untracked
        return np.array([max(float(np.mean(st[n][0] - st[n][1])), 1e-6) if n in st else k0 for n in names])
    kt_tr, kt_te = k_track(tr['names']), k_track(te['names'])
    # probe agrees with the track? (no labels: the track is measured from the video)
    has = np.array([n in st for n in te['names']])
    corr = float(np.corrcoef(np.log(kp_te[has]), np.log(kt_te[has]))[0, 1]) if has.sum() > 3 else None

    # ---- 2) PCA bottleneck (train clips only), then the latent predictor
    D = Ztr.shape[2] * Ztr.shape[3]
    Xtr = Ztr.reshape(len(Ztr), T_STEPS, D)
    Xte = Zte.reshape(len(Zte), T_STEPS, D)
    mu = Xtr.reshape(-1, D).mean(0)
    U, S, V = torch.pca_lowrank(Xtr.reshape(-1, D) - mu, q=a.pca, center=False)
    proj = lambda X: (X - mu) @ V  # noqa: E731
    Ptr, Pte = proj(Xtr).to(dev), proj(Xte).to(dev)
    sc = Ptr.reshape(-1, a.pca).std(0) + 1e-6
    Ptr, Pte = Ptr / sc, Pte / sc

    lk = lambda k: torch.tensor(np.log(k), dtype=torch.float32, device=dev)  # noqa: E731
    lp_tr, lp_te, lt_tr, lt_te = lk(kp_tr), lk(kp_te), lk(kt_tr), lk(kt_te)
    m_, s_ = lt_tr.mean(), lt_tr.std() + 1e-6
    nrm = lambda x: (x - m_) / s_  # noqa: E731

    t0 = PROBE_STEPS - 1  # history ends at the last step the probe saw

    def rollout(m, th, P):
        hist = [P[:, t0 - j] for j in range(CTX - 1, -1, -1)]
        errs = []
        with torch.no_grad():
            for t in range(t0 + 1, T_STEPS):
                nxt = m(torch.stack(hist[-CTX:], 1), th)
                errs.append((nxt - P[:, t]).pow(2).mean(-1))
                hist.append(nxt)
        return torch.stack(errs, 1).cpu().numpy()  # (N, steps)

    # early stopping on held-out TRAIN clips (same split for every variant); step 0 = copy-last
    g = torch.Generator().manual_seed(a.seed)
    pv = torch.randperm(len(Ptr), generator=g).to(dev)
    vi, ti = pv[:len(pv) // 5], pv[len(pv) // 5:]

    def train(variant):
        torch.manual_seed(a.seed)
        m = Pred(a.pca).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-2)
        th = None if variant == 'none' else nrm(lp_tr if variant == 'probe' else lt_tr)
        tv = None if th is None else th[vi]
        m.eval()
        best_v, best_sd, best_step = float(rollout(m, tv, Ptr[vi]).mean()), copy.deepcopy(m.state_dict()), 0
        m.train()
        for step in range(1, a.steps + 1):
            e = ti[torch.randint(len(ti), (a.batch,), device=dev)]
            t = torch.randint(CTX - 1, T_STEPS - 1, (a.batch,), device=dev)
            zh = torch.stack([Ptr[e, t - j] for j in range(CTX - 1, -1, -1)], 1)
            loss = (m(zh, None if th is None else th[e]) - Ptr[e, t + 1]).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            if step % 100 == 0:
                m.eval()
                v = float(rollout(m, tv, Ptr[vi]).mean())
                m.train()
                if v < best_v:
                    best_v, best_sd, best_step = v, copy.deepcopy(m.state_dict()), step
        m.load_state_dict(best_sd)
        m.best_step = best_step
        return m.eval()

    res = {'model': F_['model'], 'seed': a.seed, 'split': a.split, 'labels_used': False, 'pca': a.pca, 'steps': a.steps,
           'n_train': len(Ptr), 'n_test': len(Pte), 'n_train_tracked': len(idx),
           'probe_vs_track_logk_corr_test': corr, 'probe_val_eq_loss': best}
    shuf = torch.roll(torch.arange(len(Pte), device=dev), 1)
    persist = (Pte[:, t0:t0 + 1] - Pte[:, t0 + 1:]).pow(2).mean(-1).cpu().numpy()  # copy last step
    res['persistence'] = {'err': float(persist.mean())}
    errs = {}
    for v in ['none', 'probe', 'track']:
        m = train(v)
        th = None if v == 'none' else nrm(lp_te if v == 'probe' else lt_te)
        e = rollout(m, th, Pte)
        errs[v] = e.mean(1)
        r = {'err': float(e.mean()), 'err_by_step': e.mean(0).tolist(), 'best_step': m.best_step}
        if v != 'none':
            es = rollout(m, th[shuf], Pte).mean(1)
            r['err_theta_from_other_clip'] = float(es.mean())
            r['none_minus_this'] = boot(errs['none'] - errs[v], seed=a.seed)
            r['rel_vs_none'] = float(errs[v].mean() / errs['none'].mean())
            r['uses_theta'] = boot(es - errs[v], seed=a.seed)
        res[v] = r
        print(v, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()
                  if not isinstance(x, (dict, list))}, flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('feats')
    f.add_argument('--root', required=True)
    f.add_argument('--model', required=True)
    f.add_argument('--out', required=True)
    f.add_argument('--batch', type=int, default=8)
    f.add_argument('--workers', type=int, default=6)
    f.add_argument('--window', type=int, default=64, help='frames 0..window-1 (objects stop by ~frame 22-57)')
    e = sub.add_parser('eval')
    e.add_argument('--feats', required=True)
    e.add_argument('--tracks', required=True)
    e.add_argument('--out', required=True)
    e.add_argument('--seed', type=int, default=0)
    e.add_argument('--probe-steps', type=int, default=3000)
    e.add_argument('--steps', type=int, default=3000)
    e.add_argument('--batch', type=int, default=128)
    e.add_argument('--lr', type=float, default=3e-4)
    e.add_argument('--pca', type=int, default=64)
    e.add_argument('--split', default='author', choices=['author', 'random'],
                   help='author: train / test sets of PhysVid (test = unseen objects); random: 50/50 over all clips')
    a = ap.parse_args()
    cmd_feats(a) if a.cmd == 'feats' else cmd_eval(a)


if __name__ == '__main__':
    main()

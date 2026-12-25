"""Fix 2: a better equation for PhysVid elasticity (label-free).

B2 used a bounce-height ratio (restitution), which even from true states
only reaches Pearson 0.48-0.64 with the label (an MPM stiffness). A contact
model matches the physics: while the ball is pressed into the floor
(y below the impact height), per-frame velocity change follows
    Δv = -g - K·(y - y_floor) - C·v        (spring K, damper C)
K fitted from the logged states correlates 0.98 with the label.
Equation variants (spring only / damper only / spring+damper) are compared
by held-out one-step error on the states (no labels) and the best is used.

The probe reads frozen video features (V-JEPA 2) and outputs θ=(K, C),
trained only to make the contact equation reproduce the logged velocities.
Split: 70% of PhysVid elasticity test1 for training (labels unused), 30%
for testing. Reported: Pearson/Spearman of K vs the label, next to the
direct fit from true states (ceiling) and a readout trained WITH labels on
the same 70% (reference).

  python scripts/bench/physvid_elastic.py feats --root ~/sarayu/bench/physvid \
      --model vjepa2_l --out feats/physvid_el/vjepa2_l.pt
  python scripts/bench/physvid_elastic.py eval --feats feats/physvid_el/vjepa2_l.pt \
      --root ~/sarayu/bench/physvid --out runs/bench/physvid_el/vjepa2_l_s0.json
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(__file__))
from physvid import MEAN, STD, Attn, Clips, encoder, label_of, pearson  # noqa: E402


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])


def videos(root):
    return sorted(glob.glob(f'{root}/video_zips/elasticity_absolute/*test1*/**/*_rgb.mp4', recursive=True))


def contact_data(vel_path):
    v = np.array([json.load(open(vel_path))[str(i)] for i in range(200)], float)
    dv = np.diff(v)
    gd = np.median(dv[:20])  # free fall
    y = np.cumsum(v)
    i0 = int(np.argmin(v))
    c = np.where(y[:-1] < y[i0])[0]
    if len(c) < 3:
        return None
    return {'y': -(y[c] - y[i0]), 'v': -v[c], 't': dv[c] - gd}  # t = K*y' + C*v'


def cmd_feats(a):
    dev = torch.device('cuda')
    f, n = encoder(a.model, dev)
    paths = videos(a.root)
    dl = torch.utils.data.DataLoader(Clips(paths, n), batch_size=a.batch, num_workers=a.workers)
    Z, keep = [], []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for x, i in dl:
            Z.append(f(((x - MEAN) / STD).to(dev)).half().cpu())
            keep.append(i)
    Z, keep = torch.cat(Z), torch.cat(keep)
    ok = keep >= 0
    sel = [paths[i] for i in keep[ok].tolist()]
    out = {'model': a.model, 'z': Z[ok], 'names': [os.path.basename(p)[:-len('_rgb.mp4')] for p in sel],
           'vel': [p[:-len('_rgb.mp4')] + '_vel.json' for p in sel]}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(out, a.out)
    print(f'[elastic] {a.model}: {int(ok.sum())}/{len(paths)}')


VARIANTS = {'spring+damper': (1, 1), 'spring': (1, 0), 'damper': (0, 1)}


def cmd_eval(a):
    dev = torch.device('cuda')
    F_ = torch.load(a.feats)
    data = [contact_data(p) if os.path.exists(p) else None for p in F_['vel']]
    keep = [i for i, d in enumerate(data) if d is not None]
    names = [F_['names'][i] for i in keep]
    Z = F_['z'][keep].float()
    y = np.array([label_of(n) for n in names], float)
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(keep))
    ntr = int(0.7 * len(keep))
    tr, te = perm[:ntr], perm[ntr:]
    Lm = max(len(data[i]['t']) for i in keep)
    Y, V, T, M = (torch.zeros(len(keep), Lm) for _ in range(4))
    for j, i in enumerate(keep):
        d = data[i]
        k = len(d['t'])
        Y[j, :k], V[j, :k], T[j, :k], M[j, :k] = (torch.tensor(d['y']), torch.tensor(d['v']),
                                                  torch.tensor(d['t']), 1)
    Y, V, T, M = (x.to(dev) for x in (Y, V, T, M))
    sy, sv, st = (float(x[M > 0].std()) for x in (Y, V, T))

    def resid(th, idx, use):
        K = th[:, 0:1] * use[0]
        C = th[:, 1:2] * use[1]
        pred = K * Y[idx] / sy * st + C * V[idx] / sv * st
        return (((pred - T[idx]) / st) ** 2 * M[idx]).sum() / M[idx].sum()

    # ceiling + equation selection: direct per-video least squares on states
    def direct(use, idx):
        out = []
        for j in idx:
            m = M[j] > 0
            cols = [c for c, u in zip([Y[j][m] / sy * st, V[j][m] / sv * st], use) if u]
            X = torch.stack(cols, 1)
            sol = torch.linalg.lstsq(X, T[j][m][:, None]).solution[:, 0]
            full = torch.zeros(2, device=dev)
            full[[k for k, u in enumerate(use) if u]] = sol
            out.append(full)
        return torch.stack(out)

    va = tr[: max(2, len(tr) // 5)]
    sel = {}
    for nm, use in VARIANTS.items():
        th = direct(use, va)
        sel[nm] = float(resid(th, torch.as_tensor(va, device=dev), use))
    best_eq = min(sel, key=sel.get)
    use = VARIANTS[best_eq]
    th_dir = direct(use, te).cpu().numpy()

    zm, zs = Z[tr].mean((0, 1), keepdim=True), Z[tr].std((0, 1), keepdim=True) + 1e-6
    Zn = ((Z - zm) / zs).to(dev)
    tr_t = torch.as_tensor(tr, device=dev)
    v_in = tr_t[: max(2, len(tr) // 5)]
    t_in = tr_t[max(2, len(tr) // 5):]

    class Head(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.a = Attn(d)
            self.b = Attn(d)

        def forward(self, z):
            return torch.stack([self.a(z), self.b(z)], 1)

    best, best_sd, best_lr = 1e18, None, None
    for lr in [1e-3, 3e-4, 1e-4]:
        torch.manual_seed(a.seed)
        net = Head(Zn.shape[-1]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
        for step in range(a.steps):
            b = t_in[torch.randint(len(t_in), (min(128, len(t_in)),), device=dev)]
            loss = resid(net(Zn[b]), b, use)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 100 == 99:
                with torch.no_grad():
                    vl = resid(net(Zn[v_in]), v_in, use).item()
                if vl < best:
                    best, best_lr = vl, lr
                    best_sd = {k: v.clone() for k, v in net.state_dict().items()}
    net = Head(Zn.shape[-1]).to(dev)
    net.load_state_dict(best_sd)
    with torch.no_grad():
        th_probe = net(Zn[torch.as_tensor(te, device=dev)]).cpu().numpy()

    # reference: readout trained WITH labels on the same training videos
    torch.manual_seed(a.seed)
    sup = Attn(Zn.shape[-1]).to(dev)
    opt = torch.optim.AdamW(sup.parameters(), lr=1e-3, weight_decay=1e-2)
    lab_tr = tr[np.isfinite(y[tr])]  # a few file names carry no parsable label
    yt = torch.tensor((np.nan_to_num(y) - y[lab_tr].mean()) / y[lab_tr].std(), dtype=torch.float32, device=dev)
    lab_t = torch.as_tensor(lab_tr, device=dev)
    for _ in range(a.steps):
        b = lab_t[torch.randint(len(lab_t), (min(128, len(lab_t)),), device=dev)]
        loss = F.mse_loss(sup(Zn[b]), yt[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        y_sup = sup(Zn[torch.as_tensor(te, device=dev)]).cpu().numpy()

    ok = np.isfinite(y[te])  # grade only test videos with a label
    yte, th_probe, th_dir, y_sup = y[te][ok], th_probe[ok], th_dir[ok], y_sup[ok]
    res = {'model': F_['model'], 'seed': a.seed, 'labels_used_by_probe': False,
           'n_train': int(ntr), 'n_test': int(len(te)),
           'equation_selected': best_eq, 'equation_heldout_error': sel, 'lr_selected': best_lr,
           'probe_K': {'pearson': pearson(th_probe[:, 0], yte), 'spearman': spearman(th_probe[:, 0], yte)},
           'direct_fit_states_K': {'pearson': pearson(th_dir[:, 0], yte), 'spearman': spearman(th_dir[:, 0], yte)},
           'labelled_readout_same_data': {'pearson': pearson(y_sup, yte), 'spearman': spearman(y_sup, yte)}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(res))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('feats')
    f.add_argument('--root', required=True)
    f.add_argument('--model', default='vjepa2_l')
    f.add_argument('--out', required=True)
    f.add_argument('--batch', type=int, default=8)
    f.add_argument('--workers', type=int, default=4)
    e = sub.add_parser('eval')
    e.add_argument('--feats', required=True)
    e.add_argument('--root', default='')
    e.add_argument('--out', required=True)
    e.add_argument('--seed', type=int, default=0)
    e.add_argument('--steps', type=int, default=3000)
    a = ap.parse_args()
    cmd_feats(a) if a.cmd == 'feats' else cmd_eval(a)


if __name__ == '__main__':
    main()

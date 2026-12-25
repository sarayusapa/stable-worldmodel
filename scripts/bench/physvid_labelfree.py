"""Label-free PhysVid: our probe, trained with NO property labels.

The PhysVid simulations log object states (box positions for friction,
ball vertical velocity for elasticity). As on dm_control, the probe reads
frozen video features and outputs a physical parameter θ. θ is trained only
to make a simple equation reproduce the logged motion; the label is never
seen.
  friction:   per-frame speed of the sliding box while moving, s_{t+1} = s_t - k,
              θ = k (deceleration per frame ∝ friction)
  elasticity: bounce, rebound height = e^2 * drop height, θ = e (restitution).
              Train split: heights from a point tracker run on the video
              (CoTracker tracks shipped with PhysVid), not the simulator.
Graded by the correlation of θ with the true label (Pearson and Spearman) on
test1 / test2, pair AUC on the relative splits (including real test3 for
friction), next to a direct fit of θ from the true states (ceiling).

  python scripts/bench/physvid_labelfree.py --feats feats/physvid/friction_vjepa2_l.pt \
      --root /workspace/bench/physvid --out runs/bench/physvid_lf/friction_vjepa2_l_s0.json
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from physvid import Attn, pair_auc, pearson  # noqa: E402


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])


def _heights(y):
    """y: vertical position, image convention (down = larger). Returns
    (drop height, rebound height) around the first impact (lowest point)."""
    i = int(np.argmax(y))
    drop = y[i] - y[:i + 1].min() if i > 0 else 0.0
    if drop <= 1e-6 or i >= len(y) - 1:
        return None
    return np.array([drop]), np.array([max(y[i] - y[i:].min(), 0.0)])


def states(root, prop):
    """name -> per-sample equation data, from the logged simulation states."""
    suf = '_pos.json' if prop == 'friction' else '_vel.json'
    out = {}
    for f in glob.glob(f'{root}/video_zips/{prop}_absolute/**/*{suf}', recursive=True):
        d = json.load(open(f))
        name = os.path.basename(f)[:-len(suf)]
        if prop == 'friction':
            x = np.array([d[str(i)]['position'] for i in range(len(d))
                          if d[str(i)]['phase'] == 'simulation'])[:, :2]
            s = np.linalg.norm(np.diff(x, axis=0), axis=1)
            mv = np.where(s[:-1] > 1e-5)[0]
            if len(mv) >= 10:
                out[name] = (s[mv], s[mv + 1])
        else:  # integrate the logged vertical velocity to heights
            y = np.cumsum(np.array([d[str(i)] for i in range(len(d))], float))
            hd = _heights(-y)  # _heights expects image-style y (down)
            if hd:
                out[name] = hd
    if prop == 'elasticity':
        # splits without simulator logs (train): state measured FROM THE VIDEO
        # by a point tracker (CoTracker mean track shipped with PhysVid).
        for f in glob.glob(f'{root}/video_zips/elasticity_absolute/**/cotracker_mean_representation_*.json',
                           recursive=True):
            for name, tr in json.load(open(f)).items():
                if name in out:
                    continue
                hd = _heights(np.array(tr, float)[:, 1])  # image y (down)
                if hd:
                    out[name] = hd
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feats', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=8000)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lrs', default='1e-3,3e-4,1e-4',
                    help='learning rates tried; kept by held-out EQUATION loss (no labels)')
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device('cuda')
    F_ = torch.load(a.feats)
    prop, S = F_['prop'], F_['splits']
    assert prop in ('friction', 'elasticity')
    st = states(a.root, prop)

    tr = S['abs_train']
    idx = [i for i, n in enumerate(tr['names']) if n in st]
    Z = tr['z'][idx].float()
    zm, zs = Z.mean((0, 1), keepdim=True), Z.std((0, 1), keepdim=True) + 1e-6
    Zn = ((Z - zm) / zs).to(dev)
    L = max(len(st[tr['names'][i]][0]) for i in idx)
    A = torch.zeros(len(idx), L)
    B = torch.zeros(len(idx), L)
    M = torch.zeros(len(idx), L)
    for j, i in enumerate(idx):
        x, y = st[tr['names'][i]]
        A[j, :len(x)], B[j, :len(y)], M[j, :len(x)] = torch.tensor(x), torch.tensor(y), 1
    A, B, M = A.to(dev), B.to(dev), M.to(dev)
    if prop == 'friction':  # label-free scale: the typical per-frame speed change
        k0 = float(((A - B) * M).sum() / M.sum())
    net = None

    def theta(z):
        h = net(z)
        return k0 * torch.exp(h) if prop == 'friction' else torch.sigmoid(h)

    def eq_loss(th, a_, b_, m_):
        if prop == 'friction':  # moving frames only: s_{t+1} = s_t - k, in units of k0
            return (((a_ - th[:, None] - b_) / k0) ** 2 * m_).sum() / m_.sum()
        r = (b_ / a_.clamp_min(1e-9)).clamp(0, 1.5)  # rebound / drop height
        return ((th[:, None] ** 2 - r) ** 2 * m_).sum() / m_.sum()  # h_out = e^2 h_in

    perm = torch.randperm(len(Zn), device=dev)
    nv = max(1, len(Zn) // 10)
    va, trn = perm[:nv], perm[nv:]
    best, best_sd, best_lr, tried = 1e18, None, None, {}
    for lr in [float(x) for x in a.lrs.split(',')]:
        torch.manual_seed(a.seed)
        net = Attn(Zn.shape[-1]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
        run_best = 1e18
        for step in range(a.steps):
            b = trn[torch.randint(len(trn), (a.batch,), device=dev)]
            loss = eq_loss(theta(Zn[b]), A[b], B[b], M[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 200 == 199:
                with torch.no_grad():
                    vl = eq_loss(theta(Zn[va]), A[va], B[va], M[va]).item()
                run_best = min(run_best, vl)
                if vl < best:
                    best, best_lr = vl, lr
                    best_sd = {k: v.clone() for k, v in net.state_dict().items()}
        tried[str(lr)] = run_best
    net = Attn(Zn.shape[-1]).to(dev)
    net.load_state_dict(best_sd)

    def predict(z):
        with torch.no_grad():
            return torch.cat([theta(((z[i:i + 512].float() - zm) / zs).to(dev)).cpu()
                              for i in range(0, len(z), 512)]).numpy()

    def direct(names):  # ceiling: fit θ per video from its true states
        out = []
        for n in names:
            x, y = st[n]
            out.append(float(np.mean(x - y)) if prop == 'friction' else float(np.sqrt(y[0] / x[0])))
        return np.array(out)

    res = {'prop': prop, 'model': F_['model'], 'seed': a.seed, 'labels_used': False,
           'n_train': len(idx), 'val_eq_loss': best, 'lr_selected': best_lr,
           'val_eq_loss_by_lr': tried}
    for name, s in S.items():
        if name == 'abs_train':
            continue
        th = predict(s['z'])
        ys = s['y']
        if name.startswith('abs'):
            ok = [i for i, y in enumerate(ys) if y is not None]
            if len(ok) > 2:
                r = {'pearson': pearson(th[ok], [ys[i] for i in ok]),
                     'spearman': spearman(th[ok], [ys[i] for i in ok]), 'n': len(ok)}
                ok_s = [i for i in ok if s['names'][i] in st]
                if len(ok_s) > 2:
                    d = direct([s['names'][i] for i in ok_s])
                    yy = [ys[i] for i in ok_s]
                    r['direct_fit_states'] = {'pearson': pearson(d, yy), 'spearman': spearman(d, yy)}
                res[name] = r
        else:
            auc, n = pair_auc(th, s['names'], ys)
            res[name] = {'auc': auc, 'pairs': n}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(res))


if __name__ == '__main__':
    main()

"""Real video: does the probe's θ improve forecasts of real motion? (PhysVid friction, test3)

physvid_real.py showed the label-free probe reads friction from real clips
(pair AUC 0.93), but it saw the whole clip. Here it sees only the start:
  features   frozen V-JEPA 2 on frames 0 .. start+OBS of each clip (the push
             and the first OBS frames of sliding), nothing after
  probe      trained label-free as in physvid_real.py on the train clips (their
             tracked speeds must follow s_{t+1} = s_t - k)
  forecast   on each test clip, from the last observed speed, roll
             s_{t+1} = max(s_t - k, 0) forward and predict how far the object
             still slides (object sizes) and when it stops
k for the forecast, four ways:
  default  one k for all clips (mean over the train tracks)
  track    k fitted to the same OBS observed speeds (system identification on
           the observed frames, no world model)
  probe    our probe on the early features (no labels)
  full     k fitted to the whole test track (uses the future: ceiling)
Graded against the tracked future (OpenCV optical flow, track_friction.py).

  python scripts/bench/physvid_forecast.py feats --root ~/sarayu/bench/physvid \
      --tracks feats/physvid_real/friction_tracks.json --out feats/physvid_real/vjepa2_l_obs6.pt
  python scripts/bench/physvid_forecast.py eval --feats feats/physvid_real/vjepa2_l_obs6.pt \
      --tracks feats/physvid_real/friction_tracks.json --out runs/bench/physvid_forecast/vjepa2_l_s0.json
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from physvid import MEAN, STD, Attn, _frames, encoder  # noqa: E402
from physvid_real import moving_pairs, real_videos  # noqa: E402


class EarlyClips(torch.utils.data.Dataset):
    """16 frames spread over 0 .. start+obs of each clip (nothing later)."""

    def __init__(self, paths, tracks, obs, n):
        self.paths, self.tracks, self.obs, self.n = paths, tracks, obs, n

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        name = os.path.basename(self.paths[i])[:-len('_rgb.mp4')]
        tr = self.tracks.get(name)
        try:
            if tr is None or len(tr['speed']) < self.obs + 2:
                raise ValueError
            fr = _frames(self.paths[i])
            last = min(len(fr) - 1, tr['start'] + self.obs)  # speed[obs-1] ends at frame start+obs
            idx = np.linspace(0, last, self.n).round().astype(int)
            x = torch.from_numpy(np.stack([fr[j] for j in idx])).permute(0, 3, 1, 2)
            x = F.interpolate(x.float(), size=(256, 256), mode='bilinear', align_corners=False)
            return x / 255.0, i
        except Exception:
            return torch.zeros(self.n, 3, 256, 256), -1


def cmd_feats(a):
    dev = torch.device('cuda')
    tracks = json.load(open(a.tracks))
    f, n = encoder(a.model, dev)
    out = {'model': a.model, 'obs': a.obs}
    for name, paths in zip(['train', 'test'], real_videos(a.root)):
        dl = torch.utils.data.DataLoader(EarlyClips(paths, tracks, a.obs, n), batch_size=a.batch,
                                         num_workers=a.workers)
        Z, keep = [], []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for x, i in dl:
                Z.append(f(((x - MEAN) / STD).to(dev)).half().cpu())
                keep.append(i)
        Z, keep = torch.cat(Z), torch.cat(keep)
        ok = keep >= 0
        out[name] = {'z': Z[ok], 'names': [os.path.basename(paths[i])[:-len('_rgb.mp4')]
                                           for i in keep[ok].tolist()]}
        print(f'[forecast] {a.model} {name}: {int(ok.sum())}/{len(paths)} (obs {a.obs})', flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(out, a.out)


def roll(s0, k, n):
    """Speeds after s0 under s_{t+1} = max(s_t - k, 0), n steps."""
    out, s = [], s0
    for _ in range(n):
        s = max(s - k, 0.0)
        out.append(s)
    return np.array(out)


def cmd_eval(a):
    torch.manual_seed(a.seed)
    dev = torch.device('cuda')
    F_ = torch.load(a.feats)
    obs = F_['obs']
    tracks = json.load(open(a.tracks))
    peak = np.median([max(t['speed']) for t in tracks.values() if t['speed']])
    thr = 0.05 * peak
    st = {n: p for n, t in tracks.items() if (p := moving_pairs(t['speed'], thr)) is not None}

    # ---- probe on early features, trained on train clips' tracked speeds (as physvid_real.py)
    tr = F_['train']
    idx = [i for i, n in enumerate(tr['names']) if n in st]
    Z = tr['z'][idx].float()
    zm, zs = Z.mean((0, 1), keepdim=True), Z.std((0, 1), keepdim=True) + 1e-6
    Zn = ((Z - zm) / zs).to(dev)
    L = max(len(st[tr['names'][i]][0]) for i in idx)
    A, B, M = (torch.zeros(len(idx), L) for _ in range(3))
    for j, i in enumerate(idx):
        x, y = st[tr['names'][i]]
        A[j, :len(x)], B[j, :len(y)], M[j, :len(x)] = torch.tensor(x), torch.tensor(y), 1
    A, B, M = A.to(dev), B.to(dev), M.to(dev)
    k0 = abs(float(((A - B) * M).sum() / M.sum())) or 1e-4

    def eq_loss(th, a_, b_, m_):
        return (((a_ - th[:, None] - b_) / k0) ** 2 * m_).sum() / m_.sum()

    perm = torch.randperm(len(Zn), device=dev)
    nv = max(2, len(Zn) // 5)
    va, trn = perm[:nv], perm[nv:]
    best, best_sd, best_lr = 1e18, None, None
    for lr in [1e-3, 3e-4, 1e-4]:
        torch.manual_seed(a.seed)
        net = Attn(Zn.shape[-1]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
        for step in range(a.steps):
            b = trn[torch.randint(len(trn), (min(64, len(trn)),), device=dev)]
            loss = eq_loss(k0 * torch.exp(net(Zn[b])), A[b], B[b], M[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 100 == 99:
                with torch.no_grad():
                    vl = eq_loss(k0 * torch.exp(net(Zn[va])), A[va], B[va], M[va]).item()
                if vl < best:
                    best, best_lr = vl, lr
                    best_sd = {k: v.clone() for k, v in net.state_dict().items()}
    net = Attn(Zn.shape[-1]).to(dev)
    net.load_state_dict(best_sd)
    te = F_['test']
    with torch.no_grad():
        k_probe = (k0 * torch.exp(net(((te['z'].float() - zm) / zs).to(dev)))).cpu().numpy()

    # ---- forecast the rest of each test clip
    rows = {m: {'dist_abs': [], 'dist_rel': [], 'stop_abs': [], 'pred': []} for m in ('default', 'track', 'probe', 'full')}
    n_used, truth = 0, []
    for j, name in enumerate(te['names']):
        s = np.asarray(tracks[name]['speed'], float)
        if len(s) < obs + 3 or name not in st:
            continue
        past, fut = s[:obs], s[obs:]
        if past[-1] <= thr or fut.sum() <= 0:  # already stopped: nothing to forecast
            continue
        d_obs = past[:-1] - past[1:]
        ks = {'default': k0, 'track': max(float(d_obs.mean()), 1e-6), 'probe': float(k_probe[j]),
              'full': max(float(np.mean(st[name][0] - st[name][1])), 1e-6)}
        true_dist = float(fut.sum())
        truth.append(true_dist)
        true_stop = int(np.argmax(fut <= thr)) if (fut <= thr).any() else len(fut)
        for m, k in ks.items():
            f = roll(past[-1], k, len(fut))
            pd = float(f.sum())
            ps = int(np.argmax(f <= thr)) if (f <= thr).any() else len(f)
            rows[m]['dist_abs'].append(abs(pd - true_dist))
            rows[m]['dist_rel'].append(abs(pd - true_dist) / true_dist)
            rows[m]['stop_abs'].append(abs(ps - true_stop))
            rows[m]['pred'].append(pd)
        n_used += 1
    res = {'model': F_['model'], 'seed': a.seed, 'obs_steps': obs, 'labels_used': False,
           'n_train_tracked': len(idx), 'n_test_forecast': n_used, 'k_default': k0,
           'lr_selected': best_lr, 'val_eq_loss': best}
    from scipy.stats import spearmanr
    for m, r in rows.items():
        res[m] = {k: {'median': float(np.median(v)), 'mean': float(np.mean(v))} for k, v in r.items() if k != 'pred'}
        # ranking: does the forecast order clips by how far they still slide? (scale-free)
        res[m]['spearman_dist'] = float(spearmanr(r['pred'], truth)[0])
    # paired comparison, probe vs the baselines (per clip, bootstrap of the mean difference)
    rng = np.random.default_rng(a.seed)
    for b in ('default', 'track'):
        d = np.array(rows[b]['dist_abs']) - np.array(rows['probe']['dist_abs'])
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        res[f'{b}_minus_probe_dist_abs'] = {'mean': float(d.mean()), 'ci95': [float(np.percentile(bs, 2.5)),
                                                                              float(np.percentile(bs, 97.5))]}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps({m: [round(res[m]['dist_abs']['median'], 3), round(res[m]['spearman_dist'], 3)] for m in rows}), n_used, 'clips')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('feats')
    f.add_argument('--root', required=True)
    f.add_argument('--tracks', required=True)
    f.add_argument('--model', default='vjepa2_l')
    f.add_argument('--obs', type=int, default=6)
    f.add_argument('--out', required=True)
    f.add_argument('--batch', type=int, default=8)
    f.add_argument('--workers', type=int, default=4)
    e = sub.add_parser('eval')
    e.add_argument('--feats', required=True)
    e.add_argument('--tracks', required=True)
    e.add_argument('--out', required=True)
    e.add_argument('--seed', type=int, default=0)
    e.add_argument('--steps', type=int, default=3000)
    a = ap.parse_args()
    cmd_feats(a) if a.cmd == 'feats' else cmd_eval(a)


if __name__ == '__main__':
    main()

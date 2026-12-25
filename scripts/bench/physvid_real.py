"""Fix 1: label-free adaptation to REAL video (PhysVid friction, test3).

A readout trained on simulated videos fails on real ones (B1, B2; also in
the PhysVid paper, which fixes it with labelled real videos). Our probe needs
states, not labels, and states can be measured on real video by tracking
(scripts/bench/track_friction.py, OpenCV optical flow). So:
  train: the real "train" clips of test3 (abs + relative), labels NOT used;
         the probe reads frozen V-JEPA 2 features and outputs k, trained only
         so that the tracked speeds follow s_{t+1} = s_t - k.
  test:  the real relative test pairs (video_N_id_0 vs id_1, labels in the
         file names): ROC-AUC of "id_0 has more friction".
Reported next to: k measured directly from the track (no world model).
Learning rate chosen by held-out equation error (no labels).

  python scripts/bench/physvid_real.py feats --root ~/sarayu/bench/physvid \
      --model vjepa2_l --out feats/physvid_real/vjepa2_l.pt
  python scripts/bench/physvid_real.py eval --feats feats/physvid_real/vjepa2_l.pt \
      --tracks feats/physvid_real/friction_tracks.json --out runs/bench/physvid_real/vjepa2_l_s0.json
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from physvid import MEAN, STD, Attn, Clips, encoder, label_of, pair_auc  # noqa: E402


def real_videos(root):
    vids = sorted(glob.glob(f'{root}/video_zips/friction_*/7.18_friction_test3*/**/*_rgb.mp4', recursive=True))
    train = [v for v in vids if '_train/' in v]
    test = [v for v in vids if '_relative_test/' in v]
    return train, test


def cmd_feats(a):
    dev = torch.device('cuda')
    f, n = encoder(a.model, dev)
    out = {'model': a.model}
    for name, paths in zip(['train', 'test'], real_videos(a.root)):
        dl = torch.utils.data.DataLoader(Clips(paths, n), batch_size=a.batch, num_workers=a.workers)
        Z, keep = [], []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for x, i in dl:
                Z.append(f(((x - MEAN) / STD).to(dev)).half().cpu())
                keep.append(i)
        Z, keep = torch.cat(Z), torch.cat(keep)
        ok = keep >= 0
        names = [os.path.basename(paths[i])[:-len('_rgb.mp4')] for i in keep[ok].tolist()]
        out[name] = {'z': Z[ok], 'names': names}
        print(f'[real] {a.model} {name}: {int(ok.sum())}/{len(paths)}', flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(out, a.out)


def moving_pairs(speed, thr):
    s = np.asarray(speed, float)
    mv = np.where(s[:-1] > thr)[0]
    return (s[mv], s[mv + 1]) if len(mv) >= 5 else None


def cmd_eval(a):
    torch.manual_seed(a.seed)
    dev = torch.device('cuda')
    F_ = torch.load(a.feats)
    tracks = json.load(open(a.tracks))
    peak = np.median([max(t['speed']) for t in tracks.values() if t['speed']])
    thr = 0.05 * peak  # "moving" = above 5% of a typical peak speed
    st = {n: p for n, t in tracks.items() if (p := moving_pairs(t['speed'], thr)) is not None}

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
    k0 = float(((A - B) * M).sum() / M.sum())
    k0 = abs(k0) if abs(k0) > 1e-9 else 1e-4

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
    ys = [label_of(n) for n in te['names']]
    k_track = np.array([float(np.mean(st[n][0] - st[n][1])) if n in st else np.nan for n in te['names']])
    ok = ~np.isnan(k_track)
    auc_probe, n_p = pair_auc(k_probe, te['names'], ys)
    auc_track, n_t = pair_auc(np.where(ok, k_track, np.nanmedian(k_track)), te['names'], ys)
    res = {'model': F_['model'], 'seed': a.seed, 'labels_used': False,
           'n_train_tracked': len(idx), 'n_train_videos': len(tr['names']),
           'n_test_tracked': int(ok.sum()), 'n_test_videos': len(te['names']),
           'lr_selected': best_lr, 'val_eq_loss': best,
           'auc_probe_real_test': auc_probe, 'pairs': n_p,
           'auc_tracking_only': auc_track}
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
    e.add_argument('--tracks', required=True)
    e.add_argument('--out', required=True)
    e.add_argument('--seed', type=int, default=0)
    e.add_argument('--steps', type=int, default=3000)
    a = ap.parse_args()
    cmd_feats(a) if a.cmd == 'feats' else cmd_eval(a)


if __name__ == '__main__':
    main()

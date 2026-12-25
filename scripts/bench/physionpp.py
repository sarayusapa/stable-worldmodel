"""Physion++ (Tung et al., NeurIPS 2023) with frozen video encoders.

Each trial is a video in which objects with hidden properties (mass, friction,
bounciness, deformability) interact. The clip is cut at
`start_frame_for_prediction`; the task is to predict whether the red target
object will touch the yellow zone. Protocol (as in Physion / Physion++): the
encoder is frozen; a logistic-regression readout on the features of the
pre-cut frames is trained on the readout set and tested on the test set.
Accuracy per property group (and over all groups).

  python scripts/bench/physionpp.py feats --root /workspace/bench/physionpp \
      --model vjepa2_l --out feats/physionpp/vjepa2_l.pt
  python scripts/bench/physionpp.py eval --feats feats/physionpp/vjepa2_l.pt \
      --out runs/bench/physionpp/vjepa2_l.json
"""

import argparse
import csv
import glob
import json
import os
import pickle
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(__file__))
from physvid import MEAN, STD, encoder  # noqa: E402

GROUPS = ['mass', 'friction', 'bouncy', 'deform']


def group_of(path):
    return next(g for g in GROUPS if f'/{g}_' in path or os.path.basename(path).startswith(g))


def _label(pk):
    try:
        st = pickle.load(open(pk, 'rb'))['static']
    except Exception:
        return None
    mp4 = pk.replace('.pkl', '_img.mp4')
    if not os.path.exists(mp4):
        return None
    return (mp4, int(st['start_frame_for_prediction']),
            int(bool(st['does_target_contact_zone'])), group_of(pk))


def readout_trials(root):
    """Labels live in large per-trial pickles: read them in parallel, cache."""
    cache = f'{root}/readout_labels.json'
    if os.path.exists(cache):
        return [tuple(t) for t in json.load(open(cache))]
    from multiprocessing import Pool
    pks = sorted(glob.glob(f'{root}/readout_data/readout_data_v1/*/*/[0-9][0-9][0-9][0-9].pkl'))
    with Pool(48) as pool:
        out = [t for t in pool.map(_label, pks, chunksize=4) if t is not None]
    json.dump(out, open(cache, 'w'))
    return out


def test_trials(root):
    out = []
    base = f'{root}/test_data/testdata_v1'
    for c in sorted(glob.glob(f'{base}/*.csv')):
        for r in csv.DictReader(open(c)):
            parts = r['full_stim_paths'].split('/')
            mp4 = os.path.join(base, *parts[-3:])
            if os.path.exists(mp4):
                out.append((mp4, int(r['start_frame_for_prediction']),
                            int(r['target_hit_zone_labels'] == 'True'), group_of(mp4)))
    return out


def read_prefix(path, stop, n=16, size=256):
    import av
    frames = []
    with av.open(path) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i >= stop:
                break
            frames.append(f.to_ndarray(format='rgb24'))
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    x = torch.from_numpy(np.stack([frames[i] for i in idx])).permute(0, 3, 1, 2)
    x = F.interpolate(x.float(), size=(size, size), mode='bilinear', align_corners=False)
    return x / 255.0


class Clips(torch.utils.data.Dataset):
    def __init__(self, trials, n):
        self.t, self.n = trials, n

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        try:
            return read_prefix(self.t[i][0], self.t[i][1], self.n), i
        except Exception:
            return torch.zeros(self.n, 3, 256, 256), -1


def cmd_feats(a):
    dev = torch.device('cuda')
    f, n = encoder(a.model, dev)
    out = {'model': a.model}
    t0 = time.time()
    for name, trials in [('readout', readout_trials(a.root)), ('test', test_trials(a.root))]:
        dl = torch.utils.data.DataLoader(Clips(trials, n), batch_size=a.batch, num_workers=a.workers)
        Z, keep = [], []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for x, i in dl:
                Z.append(f(((x - MEAN) / STD).to(dev)).half().cpu())
                keep.append(i)
        Z, keep = torch.cat(Z), torch.cat(keep)
        ok = keep >= 0
        tr = [trials[i] for i in keep[ok].tolist()]
        out[name] = {'z': Z[ok], 'y': [t[2] for t in tr], 'group': [t[3] for t in tr],
                     'path': [t[0] for t in tr]}
        print(f'[physion++] {a.model} {name}: {int(ok.sum())}/{len(trials)} {time.time() - t0:.0f}s', flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(out, a.out)


def cmd_eval(a):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    F_ = torch.load(a.feats)

    def flat(z):  # (N, tokens, D) -> mean and std over tokens
        z = z.float()
        return torch.cat([z.mean(1), z.std(1)], 1).numpy()

    Xr, yr, gr = flat(F_['readout']['z']), np.array(F_['readout']['y']), np.array(F_['readout']['group'])
    Xt, yt, gt = flat(F_['test']['z']), np.array(F_['test']['y']), np.array(F_['test']['group'])
    res = {'model': F_['model'], 'n_readout': len(yr), 'n_test': len(yt)}
    for g in GROUPS + ['all']:
        mr = np.ones_like(yr, bool) if g == 'all' else gr == g
        mt = np.ones_like(yt, bool) if g == 'all' else gt == g
        if mr.sum() < 10 or mt.sum() < 10:
            continue
        sc = StandardScaler().fit(Xr[mr])
        best = None
        for C in [1e-3, 1e-2, 1e-1, 1.0]:  # C chosen by 5-fold CV on the readout set
            from sklearn.model_selection import cross_val_score
            cv = cross_val_score(LogisticRegression(C=C, max_iter=3000), sc.transform(Xr[mr]), yr[mr], cv=5).mean()
            if best is None or cv > best[0]:
                best = (cv, C)
        clf = LogisticRegression(C=best[1], max_iter=3000).fit(sc.transform(Xr[mr]), yr[mr])
        acc = float((clf.predict(sc.transform(Xt[mt])) == yt[mt]).mean())
        res[g] = {'acc': acc, 'n_test': int(mt.sum()), 'C': best[1], 'cv_acc': float(best[0]),
                  'chance': float(max(yt[mt].mean(), 1 - yt[mt].mean()))}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(res))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('feats')
    f.add_argument('--root', required=True)
    f.add_argument('--model', required=True)
    f.add_argument('--out', required=True)
    f.add_argument('--batch', type=int, default=16)
    f.add_argument('--workers', type=int, default=6)
    e = sub.add_parser('eval')
    e.add_argument('--feats', required=True)
    e.add_argument('--out', required=True)
    a = ap.parse_args()
    cmd_feats(a) if a.cmd == 'feats' else cmd_eval(a)


if __name__ == '__main__':
    main()

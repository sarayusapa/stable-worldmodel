"""PhysVid (Zhan et al. 2025, "Inferring Dynamic Physical Properties from
Video Foundation Models"), evaluated with frozen video encoders.

Protocol follows their Table 1:
  absolute: a readout trained on the synthetic train split predicts the
            property value; Pearson r on test1 (in-distribution) and test2
            (out-of-distribution).
  relative: pairs (video_N_id_0, video_N_id_1); score each with the absolute
            readout and report ROC-AUC of "id_0 > id_1" on test1 and on test3
            (real-world videos).
Readout: a small attentive probe over the frozen tokens (one learned query,
cross-attention, linear head), as in the V-JEPA 2 evaluations.

  python scripts/bench/physvid.py feats --root /workspace/bench/physvid \
      --prop friction --model vjepa2_l --out feats/physvid/friction_vjepa2_l.pt
  python scripts/bench/physvid.py eval --feats feats/physvid/friction_vjepa2_l.pt \
      --out runs/bench/physvid/friction_vjepa2_l_s0.json --seed 0
"""

import argparse
import glob
import json
import os
import re
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

KEYS = r'(?:objRestitution|objFriction|test_test_test|E)_([0-9.]+?)(?:_|$)'
VJEPA2_HF = {'vjepa2_l': 'facebook/vjepa2-vitl-fpc64-256',
             'vjepa2_h': 'facebook/vjepa2-vith-fpc64-256',
             'vjepa2_g': 'facebook/vjepa2-vitg-fpc64-256'}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


def label_of(name):
    m = re.search(KEYS, name)
    return float(m.group(1).rstrip('.')) if m else None


def splits(root, prop):
    """{split_name: [rgb mp4 paths]} for one property."""
    out = {}
    for d in sorted(glob.glob(f'{root}/video_zips/{prop}_*/*/')):
        lane = d.split('/')[-3]  # e.g. friction_absolute
        tag = d.rstrip('/').split('/')[-1]
        kind = 'abs' if lane.endswith('absolute') else 'rel'
        if 'train' in tag and 'test3' not in tag:
            name = f'{kind}_train'
        elif 'test1' in tag:
            name = f'{kind}_test1'
        elif 'test2' in tag:
            name = f'{kind}_test2'
        elif 'test3' in tag or '16frames' in tag or '152frames' in tag:
            if tag.endswith('_train'):
                continue  # domain-adaptation data; not used
            name = f'{kind}_test3'
        else:
            continue
        vids = sorted(glob.glob(f'{d}/**/*_rgb.mp4', recursive=True))
        out.setdefault(name, []).extend(vids)
    return out


def _frames(path):
    try:
        import av
        with av.open(path) as c:
            return [f.to_ndarray(format='rgb24') for f in c.decode(video=0)]
    except ImportError:  # OpenCV fallback (omen has cv2, not av)
        import cv2
        cap, out = cv2.VideoCapture(path), []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        cap.release()
        return out


def read_clip(path, n=16, size=256):
    frames = _frames(path)
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    x = torch.from_numpy(np.stack([frames[i] for i in idx])).permute(0, 3, 1, 2)
    x = F.interpolate(x.float(), size=(size, size), mode='bilinear', align_corners=False)
    return x / 255.0  # (n, 3, size, size)


class Clips(torch.utils.data.Dataset):
    def __init__(self, paths, n):
        self.paths, self.n = paths, n

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            return read_clip(self.paths[i], self.n), i
        except Exception:
            return torch.zeros(self.n, 3, 256, 256), -1


def encoder(model, dev):
    if model in VJEPA2_HF:
        from transformers import VJEPA2Model
        m = VJEPA2Model.from_pretrained(VJEPA2_HF[model], torch_dtype=torch.bfloat16).to(dev).eval()

        def f(x):  # (B, 16, 3, 256, 256) -> (B, 8*4, D): 8 time x 2x2 space
            h = m(pixel_values_videos=x.to(torch.bfloat16), skip_predictor=True).last_hidden_state
            B, N, D = h.shape
            g = int((N // 8) ** 0.5)
            h = h.reshape(B * 8, g, g, D).permute(0, 3, 1, 2).float()
            h = F.adaptive_avg_pool2d(h, 2).flatten(2).transpose(1, 2)
            return h.reshape(B, 32, D)
        return f, 16
    if model == 'dinov2_s':
        from stable_worldmodel.wm.prejepa.module import create_backbone
        m = create_backbone('dinov2_small').to(dev).eval()

        def f(x):  # per frame; (B, 16, ...) -> (B, 16*4, 384)
            B, T = x.shape[:2]
            xi = F.interpolate(x.flatten(0, 1), size=224, mode='bilinear', align_corners=False)
            h = m(xi, interpolate_pos_encoding=True).last_hidden_state[:, 1:]
            g = int(h.shape[1] ** 0.5)
            h = h.reshape(B * T, g, g, -1).permute(0, 3, 1, 2).float()
            h = F.adaptive_avg_pool2d(h, 2).flatten(2).transpose(1, 2)
            return h.reshape(B, T * 4, -1)
        return f, 16
    raise KeyError(model)


def cmd_feats(a):
    dev = torch.device('cuda')
    f, n = encoder(a.model, dev)
    sp = splits(a.root, a.prop)
    out = {'prop': a.prop, 'model': a.model, 'splits': {}}
    t0 = time.time()
    for name, paths in sp.items():
        if a.max_per_split:
            paths = paths[:a.max_per_split]
        if name == 'abs_train' and a.max_train and len(paths) > a.max_train:
            sel = np.random.default_rng(0).choice(len(paths), a.max_train, replace=False)
            paths = [paths[i] for i in sorted(sel)]
        dl = torch.utils.data.DataLoader(Clips(paths, n), batch_size=a.batch, num_workers=a.workers)
        Z, keep = [], []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for x, i in dl:
                x = ((x - MEAN) / STD).to(dev)
                Z.append(f(x).half().cpu())
                keep.append(i)
        Z, keep = torch.cat(Z), torch.cat(keep)
        ok = keep >= 0
        names = [os.path.basename(paths[i])[:-len('_rgb.mp4')] for i in keep[ok].tolist()]
        out['splits'][name] = {'z': Z[ok], 'names': names,
                               'y': [label_of(s) for s in names]}
        print(f'[physvid] {a.prop} {a.model} {name}: {int(ok.sum())}/{len(paths)} '
              f'{time.time() - t0:.0f}s', flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(out, a.out)


class Attn(nn.Module):
    def __init__(self, d, h=256):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.kv = nn.Linear(d, 2 * h)
        self.q = nn.Parameter(torch.randn(1, 1, h) / h ** 0.5)
        self.head = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, 1))

    def forward(self, z):
        k, v = self.kv(self.norm(z)).chunk(2, -1)
        w = torch.softmax((self.q * k).sum(-1) / k.shape[-1] ** 0.5, -1)
        return self.head((w.unsqueeze(-1) * v).sum(1)).squeeze(-1)


def pearson(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.corrcoef(p, y)[0, 1])


def pair_auc(score, names, ys):
    """Relative protocol: pairs video_N_id_0 / video_N_id_1."""
    by = {}
    for s, n, y in zip(score, names, ys):
        m = re.match(r'video_(\d+)_id_(\d+)', n)
        if m and y is not None:
            by.setdefault(m.group(1), {})[int(m.group(2))] = (s, y)
    d, lab = [], []
    for g in by.values():
        if 0 in g and 1 in g and g[0][1] != g[1][1]:
            d.append(g[0][0] - g[1][0])
            lab.append(int(g[0][1] > g[1][1]))
    if len(set(lab)) < 2:
        return None, len(lab)
    return auc(d, lab), len(lab)


def auc(score, lab):
    """ROC-AUC (Mann-Whitney), no sklearn needed."""
    score, lab = np.asarray(score, float), np.asarray(lab, int)
    pos, neg = score[lab == 1], score[lab == 0]
    gt = (pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()
    return float(gt / (len(pos) * len(neg)))


def cmd_eval(a):
    torch.manual_seed(a.seed)
    dev = torch.device('cuda')
    F_ = torch.load(a.feats)
    S = F_['splits']
    tr = S['abs_train']
    ytr = np.array(tr['y'], float)
    keep = ~np.isnan(ytr)
    tf = (lambda y: np.log(y)) if a.log else (lambda y: y)
    yt = tf(ytr[keep])
    mu, sd = yt.mean(), yt.std() + 1e-8
    Z = tr['z'][torch.from_numpy(keep)].float()
    zm, zs = Z.mean((0, 1), keepdim=True), Z.std((0, 1), keepdim=True) + 1e-6
    Zn = ((Z - zm) / zs).to(dev)
    Y = torch.tensor((yt - mu) / sd, dtype=torch.float32, device=dev)
    perm = torch.randperm(len(Zn), device=dev)
    nv = max(1, len(Zn) // 10)
    va, trn = perm[:nv], perm[nv:]
    net = Attn(Zn.shape[-1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    best, best_sd = 1e9, None
    for step in range(a.steps):
        b = trn[torch.randint(len(trn), (a.batch,), device=dev)]
        loss = F.mse_loss(net(Zn[b]), Y[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 200 == 199:
            with torch.no_grad():
                vl = F.mse_loss(net(Zn[va]), Y[va]).item()
            if vl < best:
                best, best_sd = vl, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_sd)

    def predict(z):
        with torch.no_grad():
            return torch.cat([net(((z[i:i + 512].float() - zm) / zs).to(dev)).cpu()
                              for i in range(0, len(z), 512)]).numpy()

    res = {'prop': F_['prop'], 'model': F_['model'], 'seed': a.seed,
           'n_train': int(keep.sum()), 'val_mse_std_units': best, 'log_target': a.log}
    for name, s in S.items():
        if name == 'abs_train':
            continue
        p = predict(s['z'])
        ys = s['y']
        if name.startswith('abs'):
            ok = [i for i, y in enumerate(ys) if y is not None]
            if len(ok) > 2:
                res[name] = {'pearson': pearson(p[ok], [tf(ys[i]) for i in ok]), 'n': len(ok)}
        else:
            auc, n = pair_auc(p, s['names'], ys)
            res[name] = {'auc': auc, 'pairs': n}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(res))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('feats')
    f.add_argument('--root', required=True)
    f.add_argument('--prop', required=True, choices=['friction', 'elasticity', 'viscosity'])
    f.add_argument('--model', required=True)
    f.add_argument('--out', required=True)
    f.add_argument('--batch', type=int, default=16)
    f.add_argument('--workers', type=int, default=6)
    f.add_argument('--max-per-split', type=int, default=None)
    f.add_argument('--max-train', type=int, default=3000,
                   help='random subset of the synthetic train split for the readout')
    e = sub.add_parser('eval')
    e.add_argument('--feats', required=True)
    e.add_argument('--out', required=True)
    e.add_argument('--seed', type=int, default=0)
    e.add_argument('--steps', type=int, default=4000)
    e.add_argument('--batch', type=int, default=128)
    e.add_argument('--lr', type=float, default=1e-3)
    e.add_argument('--wd', type=float, default=1e-2)
    e.add_argument('--log', action='store_true', help='regress log(value)')
    a = ap.parse_args()
    cmd_feats(a) if a.cmd == 'feats' else cmd_eval(a)


if __name__ == '__main__':
    main()

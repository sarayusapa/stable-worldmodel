"""R6a: a recurrent, reconstruction-trained world model (DreamerV3-style RSSM).

Answers "only JEPA-style / SSL latents?": the other world models predict in
latent space without a decoder; this one is generative (pixel reconstruction)
and recurrent. World model only (no actor-critic), trained offline on a
gen_dmc.py dataset at 64x64.

RSSM (Hafner et al. 2023, DreamerV3 defaults scaled down):
  encoder   4 conv layers (DreamerV1 shapes) -> 1024-d embedding
  deter     GRU, 512
  stoch     32 categorical variables x 32 classes, 1% unimix, straight-through
  decoder   transposed convs -> 64x64 image, MSE
  KL        dyn 0.5 * KL(sg(post) || prior) + rep 0.1 * KL(post || sg(prior)),
            each with 1 nat free bits
Features (extract.py format, so controls.py / use_test.py run unchanged):
  z[t]  = [h_t, posterior probs_t]            (1536-d)
  zh[t] = [h_{t+1}, prior probs_{t+1}]        the model's prediction of z[t+1]
                                              made before seeing frame t+1

  python scripts/realwm/dreamer_wm.py train --data data/realwm/pendulum.h5 \
      --ckpt ckpt/realwm/dreamer_pendulum
  python scripts/realwm/dreamer_wm.py extract --data data/realwm/pendulum.h5 \
      --ckpt ckpt/realwm/dreamer_pendulum --out feats/dreamer_pendulum.npz \
      [--untrained] [--shuffle-frames]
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
from torch.nn import functional as F  # noqa: E402

from train_wm import episode_split, load_h5  # noqa: E402

DETER, CLS, NCAT, HID, EMB = 512, 32, 32, 512, 1024
STOCH = CLS * NCAT


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        ch = [3, 32, 64, 128, 256]
        self.net = nn.Sequential(*[m for i in range(4) for m in (
            nn.Conv2d(ch[i], ch[i + 1], 4, 2), nn.GroupNorm(1, ch[i + 1]), nn.SiLU())])

    def forward(self, x):  # (N, 3, 64, 64) in [-0.5, 0.5]
        return self.net(x).flatten(1)  # 256 * 2 * 2 = 1024


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(DETER + STOCH, 1024)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(1024, 128, 5, 2), nn.GroupNorm(1, 128), nn.SiLU(),
            nn.ConvTranspose2d(128, 64, 5, 2), nn.GroupNorm(1, 64), nn.SiLU(),
            nn.ConvTranspose2d(64, 32, 6, 2), nn.GroupNorm(1, 32), nn.SiLU(),
            nn.ConvTranspose2d(32, 3, 6, 2))

    def forward(self, f):
        return self.net(self.fc(f)[:, :, None, None])  # (N, 3, 64, 64)


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, HID), nn.LayerNorm(HID), nn.SiLU(), nn.Linear(HID, o))


class RSSM(nn.Module):
    def __init__(self, act_dim):
        super().__init__()
        self.enc, self.dec = Encoder(), Decoder()
        self.img_in = nn.Sequential(nn.Linear(STOCH + act_dim, HID), nn.LayerNorm(HID), nn.SiLU())
        self.gru = nn.GRUCell(HID, DETER)
        self.prior = mlp(DETER, STOCH)
        self.post = mlp(DETER + EMB, STOCH)

    @staticmethod
    def probs(logits):
        p = logits.view(*logits.shape[:-1], NCAT, CLS).float().softmax(-1)
        return 0.99 * p + 0.01 / CLS  # unimix

    @staticmethod
    def sample(p):
        idx = torch.distributions.Categorical(probs=p).sample()
        oh = F.one_hot(idx, CLS).float()
        return (oh + p - p.detach()).flatten(-2)  # straight-through

    def step(self, h, s, a):
        return self.gru(self.img_in(torch.cat([s, a], -1)), h)

    def observe(self, emb, act, sample=True):
        """emb (B,T,EMB), act (B,T,A) [block leaving frame t].
        Returns per t: h, post probs, prior probs (prior for t>=1 made from t-1)."""
        B, T = emb.shape[:2]
        h = emb.new_zeros(B, DETER)
        s = emb.new_zeros(B, STOCH)
        hs, posts, priors = [], [], []
        for t in range(T):
            if t > 0:
                h = self.step(h, s, act[:, t - 1])
            pr = self.probs(self.prior(h))
            po = self.probs(self.post(torch.cat([h, emb[:, t]], -1)))
            s = self.sample(po) if sample else po.flatten(-2)
            hs.append(h)
            posts.append(po)
            priors.append(pr)
            if t == 0:
                s0 = s
        st = lambda x: torch.stack(x, 1)  # noqa: E731
        return st(hs), st(posts), st(priors), s0


def kl(p, q):  # categorical KL summed over the NCAT variables, (…, NCAT, CLS)
    return (p * (p.log() - q.log())).sum(-1).sum(-1)


def to_img(px):  # uint8 (N, H, W, 3) on GPU -> (N, 3, 64, 64) in [-0.5, 0.5]
    x = px.permute(0, 3, 1, 2).float() / 255.0
    if x.shape[-1] != 64:
        x = F.interpolate(x, size=64, mode='bilinear', align_corners=False, antialias=True)
    return x - 0.5


def load(args, dev):
    d, L, O, task = load_h5(args.data)
    assert (L == L[0]).all()
    E, T = len(L), int(L[0])
    px = torch.from_numpy(d['pixels'])
    imgs = torch.cat([((to_img(px[i:i + 2048].to(dev)) + 0.5) * 255).round().to(torch.uint8).cpu()
                      for i in range(0, len(px), 2048)])  # 64px uint8, CPU
    imgs = imgs.view(E, T, 3, 64, 64)
    del d['pixels'], px  # 64 px copy is all we need
    tr, va = episode_split(E)
    act = d['action'].astype(np.float32).reshape(E, T, -1)
    a_mu, a_sd = act[tr].reshape(-1, act.shape[-1]).mean(0), act[tr].reshape(-1, act.shape[-1]).std(0) + 1e-6
    return d, imgs, act, a_mu, a_sd, tr, va, task, E, T


def train(args):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    d, imgs, act, a_mu, a_sd, tr, va, task, E, T = load(args, dev)
    an = torch.tensor((act - a_mu) / a_sd)
    m = RSSM(act.shape[-1]).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=args.lr, eps=1e-8)
    rng = np.random.default_rng(args.seed)
    t0, log = time.time(), []
    for it in range(1, args.steps + 1):
        e = rng.choice(tr, args.batch)
        st = rng.integers(0, T - args.seq + 1, args.batch)
        idx = st[:, None] + np.arange(args.seq)[None]
        x = imgs[e[:, None], idx].to(dev).float() / 255.0 - 0.5          # (B, S, 3, 64, 64)
        a = an[e[:, None], idx].to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            emb = m.enc(x.flatten(0, 1)).view(args.batch, args.seq, -1).float()
        h, po, pr, _ = m.observe(emb, a)
        # posterior samples for the decoder
        s = m.sample(po)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            rec = m.dec(torch.cat([h, s], -1).flatten(0, 1)).float()
        l_rec = (rec - x.flatten(0, 1)).pow(2).sum((1, 2, 3)).mean()
        l_dyn = kl(po.detach(), pr).clamp_min(1.0).mean()
        l_rep = kl(po, pr.detach()).clamp_min(1.0).mean()
        loss = l_rec + 0.5 * l_dyn + 0.1 * l_rep
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 100.0)
        opt.step()
        if it % 500 == 0 or it == args.steps:
            rec_ = float(l_rec)
            log.append({'step': it, 'rec': rec_, 'dyn': float(l_dyn), 'rep': float(l_rep)})
            print(f'[dreamer] {task} {it}/{args.steps} rec {rec_:.1f} dyn {float(l_dyn):.2f} '
                  f'rep {float(l_rep):.2f} {time.time() - t0:.0f}s', flush=True)
        if it % 5000 == 0 or it == args.steps:
            os.makedirs(args.ckpt, exist_ok=True)
            torch.save(m.state_dict(), os.path.join(args.ckpt, 'weights.pt'))
            json.dump({'kind': 'dreamer', 'task': task, 'act_in': int(act.shape[-1]),
                       'action_mean': a_mu.tolist(), 'action_std': a_sd.tolist(),
                       'steps_done': it, 'log': log, 'data': os.path.abspath(args.data)},
                      open(os.path.join(args.ckpt, 'meta.json'), 'w'), indent=1)


def extract(args):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d, imgs, act, a_mu, a_sd, tr, va, task, E, T = load(args, dev)
    m = RSSM(act.shape[-1]).to(dev).eval()
    if args.untrained:
        torch.manual_seed(args.seed)
        m = RSSM(act.shape[-1]).to(dev).eval()
        kind = 'dreamer_untrained'
    else:
        meta = json.load(open(os.path.join(args.ckpt, 'meta.json')))
        a_mu, a_sd = np.array(meta['action_mean'], np.float32), np.array(meta['action_std'], np.float32)
        m.load_state_dict(torch.load(os.path.join(args.ckpt, 'weights.pt'), map_location='cpu'))
        kind = 'dreamer'
    an = torch.tensor((act - a_mu) / a_sd)
    perms = np.random.default_rng(0).permuted(np.tile(np.arange(T), (E, 1)), axis=1)
    Z, ZH = [], []
    with torch.no_grad():
        for b in range(0, E, 32):
            e = np.arange(b, min(E, b + 32))
            fr = imgs[e[:, None], perms[e]] if args.shuffle_frames else imgs[e]
            x = fr.to(dev).float() / 255.0 - 0.5
            emb = m.enc(x.flatten(0, 1)).view(len(e), T, -1)
            h, po, pr, _ = m.observe(emb, an[e].to(dev), sample=False)
            z = torch.cat([h, po.flatten(-2)], -1)                     # (B, T, 1536)
            zh = torch.cat([h[:, 1:], pr[:, 1:].flatten(-2)], -1)      # predicts z[t+1]
            Z.append(z.half().cpu())
            ZH.append(zh.half().cpu())
    Z, ZH = torch.cat(Z).numpy(), torch.cat(ZH).numpy()
    shp = lambda k: d[k].reshape(E, T, *d[k].shape[1:])  # noqa: E731
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, z=Z, zh=ZH, state=shp('state'), action=shp('action'),
             theta=shp('theta')[:, 0], limit=shp('limit'), train=tr, val=va,
             task=task, wm=os.path.abspath(args.ckpt or ''), kind=kind)
    print(f'[dreamer] wrote {args.out} z{Z.shape} zh{ZH.shape}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['train', 'extract'])
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--steps', type=int, default=30000)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--seq', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--untrained', action='store_true')
    ap.add_argument('--shuffle-frames', action='store_true')
    args = ap.parse_args()
    train(args) if args.mode == 'train' else extract(args)


if __name__ == '__main__':
    main()

"""Control: same encoder as LeWM, trained WITHOUT any dynamics objective.

Is it learning to predict that puts θ in the latent? We train LeWM's exact
encoder (ViT-tiny/14 + projector to 192-d) as a plain autoencoder: each
frame is encoded on its own and decoded back to a 64x64 image. There are no
actions, no next frame and no predictor. Features are then written in
extract.py's format. As with raw pixels, zh (the "prediction") is the
current frame's latent, since there is no predictor. principle.py /
controls.py run unchanged.

Run: python scripts/realwm/ae_feats.py --data data/realwm/pendulum.h5 \
        --out feats/ae_pendulum.npz --epochs 10
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

import wm_models  # noqa: E402
from stable_worldmodel.wm.lewm.module import MLP  # noqa: E402
from train_wm import episode_split, load_h5  # noqa: E402


class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = wm_models.vit_tiny()
        self.proj = MLP(192, 2048, 192, norm_fn=nn.BatchNorm1d)
        self.fc = nn.Linear(192, 256 * 4 * 4)
        ch = [256, 128, 64, 32]
        ups = []
        for a, b in zip(ch[:-1], ch[1:]):  # 4 -> 8 -> 16 -> 32
            ups += [nn.ConvTranspose2d(a, b, 4, 2, 1), nn.GELU()]
        ups += [nn.ConvTranspose2d(32, 3, 4, 2, 1)]  # -> 64
        self.dec = nn.Sequential(*ups)

    def encode(self, px):
        x = wm_models.to_input(px)
        h = self.enc(x, interpolate_pos_encoding=True).last_hidden_state[:, 0]
        return self.proj(h)

    def forward(self, px):
        z = self.encode(px)
        return self.dec(self.fc(z).view(-1, 256, 4, 4)), z


def target(px):
    x = px.permute(0, 3, 1, 2).float() / 255.0
    return F.interpolate(x, size=64, mode='area')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = torch.device('cuda')
    d, L, O, task = load_h5(args.data)
    E, T = len(L), int(L[0])
    tr, va = episode_split(E)
    rows = np.concatenate([O[e] + np.arange(L[e]) for e in tr])
    pix = torch.from_numpy(d['pixels'])
    ae = AE().to(dev)
    opt = torch.optim.AdamW(ae.parameters(), lr=args.lr, weight_decay=1e-3)
    spe = len(rows) // args.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr,
                                                total_steps=args.epochs * spe, pct_start=0.05)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    for ep in range(args.epochs):
        ae.train()
        perm = rng.permutation(rows)
        run = []
        for i in range(spe):
            px = pix[perm[i * args.batch_size:(i + 1) * args.batch_size]].to(dev)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                rec, _ = ae(px)
                loss = F.mse_loss(rec.float(), target(px))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ae.parameters(), 1.0)
            opt.step()
            sched.step()
            run.append(loss.item())
        print(f'[ae] {task} epoch {ep + 1}/{args.epochs} rec {np.mean(run):.5f} '
              f'{time.time() - t0:.0f}s', flush=True)

    ae.eval()
    Z = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i in range(0, len(pix), 1024):
            Z.append(ae.encode(pix[i:i + 1024].to(dev)).float().cpu().half())
    Z = torch.cat(Z).numpy().reshape(E, T, -1)
    shp = lambda c: d[c].reshape(E, T, *d[c].shape[1:])  # noqa: E731
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, z=Z, zh=Z[:, :-1].copy(), state=shp('state'), action=shp('action'),
             theta=shp('theta')[:, 0], limit=shp('limit'), train=tr, val=va,
             task=task, wm='ae', kind='ae')
    print(f'[ae] wrote {args.out} z{Z.shape} ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()

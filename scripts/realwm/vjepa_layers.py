"""P-B: is θ readable at some depth of V-JEPA 2 and washed out later? (figure 4D)

Encodes every frame with a frozen V-JEPA 2 encoder (same 2-frame tubelet
input as wm_models) and saves pooled tokens (4x4 grid) from several blocks,
one extract.py-format file per block. There is no predictor per layer, so
zh = z[t] (copy prediction): the probe's residual feature becomes the latent
change z[t+1] - z[t]. Run the same "no predictor" variant on LeWM as the
reference (--from-feats).

  python scripts/realwm/vjepa_layers.py --kind vjepa2_l --data data/realwm/pendulum.h5 \
      --out-dir feats/layers --layers 4 8 12 16 20 24
  python scripts/realwm/vjepa_layers.py --from-feats feats/lewm_pendulum.npz \
      --out feats/layers/lewm_pendulum_copy.npz
then: controls.py --feats feats/layers/<file>.npz (3 seeds).
"""

import argparse
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from train_wm import episode_split, load_h5  # noqa: E402
from wm_models import VJEPA2_HF, to_input  # noqa: E402

GRID = 4


def copy_variant(src, dst):
    F_ = dict(np.load(src, allow_pickle=True))
    F_['zh'] = F_['z'][:, :-1].copy()
    F_['kind'] = str(F_['kind']) + '_copy'
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    np.savez(dst, **F_)
    print(f'[layers] wrote {dst}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', choices=sorted(VJEPA2_HF))
    ap.add_argument('--data')
    ap.add_argument('--out-dir', default='feats/layers')
    ap.add_argument('--layers', type=int, nargs='*', default=None,
                    help='1-indexed block outputs; default: 6 evenly spaced incl. the last')
    ap.add_argument('--chunk', type=int, default=64)
    ap.add_argument('--from-feats', default=None)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    if args.from_feats:
        return copy_variant(args.from_feats, args.out)

    from transformers import VJEPA2Model
    dev = torch.device('cuda')
    t0 = time.time()
    enc = VJEPA2Model.from_pretrained(VJEPA2_HF[args.kind], torch_dtype=torch.bfloat16).to(dev).eval()
    blocks = [m for n, m in enc.named_modules() if re.fullmatch(r'encoder\.layer\.\d+', n)]
    nb = len(blocks)
    layers = args.layers or sorted({round(nb * f) for f in (1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6, 1)})
    grab = {}
    for li in layers:
        blocks[li - 1].register_forward_hook(
            lambda mod, inp, out, li=li: grab.__setitem__(li, out[0] if isinstance(out, tuple) else out))
    d, L, O, task = load_h5(args.data)
    E, T = len(L), int(L[0])
    px = torch.from_numpy(d['pixels'])
    feats = {li: [] for li in layers}
    with torch.no_grad():
        for i in range(0, len(px), args.chunk):
            x = to_input(px[i:i + args.chunk].to(dev))
            x = F.interpolate(x, size=256, mode='bilinear', align_corners=False)
            v = x.unsqueeze(1).expand(-1, 2, -1, -1, -1).to(torch.bfloat16)
            enc(pixel_values_videos=v, skip_predictor=True)
            for li in layers:
                h = grab[li].float()
                g = int(h.shape[1] ** 0.5)
                h = h.reshape(-1, g, g, h.shape[-1]).permute(0, 3, 1, 2)
                h = F.adaptive_avg_pool2d(h, GRID).flatten(1)      # (n, 16 * D)
                feats[li].append(h.half().cpu())
            if i % (200 * args.chunk) == 0:
                print(f'[layers] {args.kind} {task} {i}/{len(px)} {time.time() - t0:.0f}s', flush=True)
    tr, va = episode_split(E)
    shp = lambda k: d[k].reshape(E, T, *d[k].shape[1:])  # noqa: E731
    os.makedirs(args.out_dir, exist_ok=True)
    for li in layers:
        Z = torch.cat(feats[li]).numpy().reshape(E, T, -1)
        out = os.path.join(args.out_dir, f'{args.kind}_L{li:02d}_{task}.npz')
        np.savez(out, z=Z, zh=Z[:, :-1].copy(), state=shp('state'), action=shp('action'),
                 theta=shp('theta')[:, 0], limit=shp('limit'), train=tr, val=va, task=task,
                 wm=VJEPA2_HF[args.kind], kind=f'{args.kind}_L{li}', layer=li, n_blocks=nb)
        print(f'[layers] wrote {out} z{Z.shape}', flush=True)
    print(f'[layers] done ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()

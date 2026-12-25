"""R16: flag episodes whose physics lies outside what the model was trained on.

In-range episodes (held-out, θ x0.5-2) vs out-of-range episodes (a feats file generated with
gen_dmc.py --theta-ood, θ x0.25-0.5 or x2-4). Scores per 8-step window, no labels:
  probe_range   how far the label-free probe's log θ lies outside the training box [log .5, log 2]
  probe_resid   the physics equation's error on the context with the probe's θ (how well any θ
                in the probe's repertoire explains the motion)
  wm_surprise   the world model's own one-step prediction error on the context (baseline)
Metric: AUROC (out-of-range = positive), per window and per episode (mean over its windows).

  python scripts/realwm/r16_flag.py --feats feats/lewm_cartpole.npz --ood feats/lewm_cartpole_ood.npz \
      --out runs/realwm/r16_flag/lewm_cartpole_s0.json
"""

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from controls import paired, train_probe  # noqa: E402
from dmc_physics import SOLVERS  # noqa: E402
from principle import C, W, pw_rmse, standardize, to_t, windows  # noqa: E402


def auroc(neg, pos):
    x = np.concatenate([neg, pos])
    y = np.concatenate([np.zeros(len(neg)), np.ones(len(pos))])
    r = np.argsort(np.argsort(x)) + 1.0
    return float((r[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feats', required=True)
    ap.add_argument('--ood', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--probe-steps', type=int, default=3000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    F = dict(np.load(a.feats, allow_pickle=True))
    G = dict(np.load(a.ood, allow_pickle=True))
    solver = SOLVERS[str(F['task'])]().to(dev)
    Tr = to_t(windows(F, np.asarray(F['train']), stride=4), dev)
    Vi = to_t(windows(F, np.asarray(F['val']), stride=W), dev)
    Vo = to_t(windows(G, np.arange(len(G['state'])), stride=W), dev)
    scale = (Tr['sn'] - Tr['s']).reshape(-1, Tr['s'].shape[-1]).std(0).clamp_min(1e-6)
    x_tr, x_i, x_o = standardize(paired(Tr), paired(Vi), paired(Vo))
    probe = train_probe(solver, x_tr, Tr, scale, a.probe_steps, a.seed, solver.raw_for(solver.theta_nominal))
    lo, hi = math.log(0.5), math.log(2.0)

    def scores(x, V):
        with torch.no_grad():
            th = torch.cat([solver.bound(probe(x[i:i + 512].float())) for i in range(0, len(x), 512)])
            lt = th.log()
            rng_ = (torch.relu(lo - lt) + torch.relu(lt - hi)).sum(-1)
            cs = slice(0, C)
            res = pw_rmse(solver(V['s'][:, cs], V['a'][:, cs], th[:, None].expand(-1, C, -1)),
                          V['sn'][:, cs], scale, V['mask'][:, cs])
            sur = (V['zn'][:, cs].float() - V['zh'][:, cs].float()).pow(2).mean((1, 2))
        return {'probe_range': rng_.cpu().numpy(), 'probe_resid': res.cpu().numpy(),
                'wm_surprise': sur.cpu().numpy()}
    si, so = scores(x_i, Vi), scores(x_o, Vo)
    ep_i, ep_o = Vi['ep'].cpu().numpy(), Vo['ep'].cpu().numpy()

    def per_ep(s, ep):
        return np.array([s[ep == e].mean() for e in np.unique(ep)])
    out = {'task': str(F['task']), 'kind': str(F['kind']), 'seed': a.seed,
           'n_windows': {'in': int(len(ep_i)), 'out': int(len(ep_o))}, 'auroc_window': {}, 'auroc_episode': {}}
    for k in si:
        out['auroc_window'][k] = auroc(si[k], so[k])
        out['auroc_episode'][k] = auroc(per_ep(si[k], ep_i), per_ep(so[k], ep_o))
    print(f"[r16] {out['task']} {out['kind']}: window {out['auroc_window']} episode {out['auroc_episode']}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()

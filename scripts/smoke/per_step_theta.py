"""Does the *effective* theta vary per step, and does that flag mismatch?

For each PokeWorld cell, fit ONE coordinate per transition with all
others at their true value:
  * drag  on transitions without contact   -> c_eff(t)
  * stiffness on transitions with contact  -> k_eff(t)
Report within-episode spread (CV) and correlation with the variable the
mismatch should depend on (speed for drag, overlap for stiffness).

Prediction: exact solver -> c_eff/c_true ~ 1, no correlation;
drag_exponent 2 -> c_eff ∝ |v|; contact_exponent 1.5 -> k_eff grows with
overlap. If so, within-episode theta variation is a label-free mismatch
detector (notes/gpu-findings.md).
"""

import argparse
import json

import numpy as np
import torch

from stable_worldmodel.wm.physwm import build_solver, pokeworld_episodes


def fit_one(solver, s, a, sn, theta, dim, steps=300, lr=0.05):
    raw = solver.raw_for(theta).clone().requires_grad_(True)
    opt = torch.optim.Adam([raw], lr=lr)
    base = theta.clone()
    sc = sn.std(0).clamp_min(1e-6)
    for _ in range(steps):
        th = torch.cat([base[:, :dim], solver.bound_theta(raw)[:, dim:dim + 1],
                        base[:, dim + 1:]], 1)
        loss = ((solver(s[:, None], a[:, None], th)[:, 0] - sn) / sc)[:, :4] \
            .pow(2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return solver.bound_theta(raw)[:, dim].detach()


def corr(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=64)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    torch.set_num_threads(8)
    solver = build_solver('pokeworld', dt=0.001, substeps=20)
    out = {}
    for de, ce in [(1.0, 1.0), (2.0, 1.0), (1.0, 1.5)]:
        eps, _ = pokeworld_episodes(args.episodes, 48, seed=0, render=False,
                                    drag_exponent=de, contact_exponent=ce)
        S = np.concatenate([e['state'][:-1] for e in eps])
        A = np.concatenate([e['action'][:-1] for e in eps])
        SN = np.concatenate([e['state'][1:] for e in eps])
        EP = np.concatenate([np.full(47, i) for i in range(len(eps))])
        TH = np.stack([eps[i]['theta_true'] for i in EP])
        s, a, sn, th = (torch.tensor(x, dtype=torch.float32) for x in (S, A, SN, TH))
        speed = np.linalg.norm(S[:, 2:4], axis=1)
        overlap = np.maximum(0.2 - np.linalg.norm(S[:, :2] - A, axis=1), 0)
        contact = SN[:, 4] > 0
        moving = (~contact) & (speed > 0.05)
        res = {}
        idx = np.where(moving)[0]
        c_eff = fit_one(solver, s[idx], a[idx], sn[idx], th[idx], 2).numpy()
        ratio = c_eff / TH[idx, 2]
        res['drag'] = {
            'n': int(len(idx)),
            'eff_over_true_median': float(np.median(ratio)),
            'eff_over_true_iqr': [float(np.percentile(ratio, 25)),
                                  float(np.percentile(ratio, 75))],
            'corr_with_speed': corr(ratio, speed[idx]),
            'within_episode_cv_median': float(np.median([
                ratio[EP[idx] == e].std() / ratio[EP[idx] == e].mean()
                for e in np.unique(EP[idx]) if (EP[idx] == e).sum() > 3])),
        }
        idx = np.where(contact)[0]
        k_eff = fit_one(solver, s[idx], a[idx], sn[idx], th[idx], 1).numpy()
        ratio = k_eff / TH[idx, 1]
        res['stiffness'] = {
            'n': int(len(idx)),
            'eff_over_true_median': float(np.median(ratio)),
            'eff_over_true_iqr': [float(np.percentile(ratio, 25)),
                                  float(np.percentile(ratio, 75))],
            'corr_with_overlap': corr(ratio, overlap[idx]),
        }
        out[f'drag{de}_contact{ce}'] = res
        print(f'drag={de} contact={ce}:', json.dumps(res), flush=True)
    json.dump(out, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()

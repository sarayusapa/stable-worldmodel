"""Stress-test item 7: does extraction follow identifiability?

For each world model x task x parameter (v3 results, mean over seeds):
the Cramér-Rao bound (best possible std of log θ from 8 context steps,
from the Fisher information of the exact equation; lower = easier) vs the
probe's R² of log θ. Prints the rows and Spearman correlations.

Run: python scripts/realwm/identifiability.py [runs/realwm/v3]
"""
import glob
import json
import sys

import numpy as np


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main(root='runs/realwm/v3'):
    rows = []
    for wm in ['lewm', 'dinowm', 'lewmft', 'lewmpre']:
        for t in ['pendulum', 'cartpole', 'reacher']:
            D = [json.load(open(f)) for f in sorted(glob.glob(f'{root}/{wm}_{t}_s*.json'))]
            if not D:
                continue
            for p in D[0]['theta_names']:
                g = lambda k: np.mean([d['E4_probe'][k]['r2_log_theta'][p] for d in D])  # noqa: E731
                crlb = np.mean([d['E0_solver']['crlb_std_log_theta_8steps'][p] for d in D])
                rows.append((wm, t, p, crlb, g('latent_paired_target_data'), g('states_target_data')))
    for r in rows:
        print('%-8s %-9s %-10s crlb %.4f  latent R2 %.2f  state R2 %.2f' % r)
    c, lat, st = (np.array([r[i] for r in rows]) for i in (3, 4, 5))
    lw = np.array([r[0] == 'lewm' for r in rows])
    print(f'Spearman(CRLB, latent-probe R2), all models: {spearman(c, lat):.2f} (n={len(rows)})')
    print(f'Spearman(CRLB, latent-probe R2), LeWM: {spearman(c[lw], lat[lw]):.2f} (n={lw.sum()})')
    print(f'Spearman(CRLB, true-state-probe R2): {spearman(c, st):.2f}')


if __name__ == '__main__':
    main(*sys.argv[1:])

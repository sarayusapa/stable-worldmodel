"""Summarise any directory of result JSONs (mean ± sd over seeds), by content.

  probe runs (controls.py)   error, default, % of default error removed, width
  use tests (use_test.py)    A availability, B attribution, C erasure, D steering
  θ-conditioning             rel. 5-step error, uses-θ test

  python scripts/realwm/summarize_r.py runs/realwm/use runs/realwm/width runs/realwm/pod
"""
import glob
import json
import re
import sys
from collections import defaultdict

import numpy as np


def ms(v):
    v = np.array([x for x in v if x is not None], float)
    if len(v) == 0:
        return 'n/a'
    return f'{v.mean():.3f}±{v.std():.3f}' if len(v) > 1 else f'{v.mean():.3f}'


def main():
    for D in sys.argv[1:] or ['runs/realwm/use']:
        groups = defaultdict(list)
        for f in sorted(glob.glob(f'{D}/*.json')):
            groups[re.sub(r'_s\d+\.json$', '', f.split('/')[-1]).replace('.json', '')].append(
                json.load(open(f)))
        print(f'\n===== {D} ({len(groups)} groups)')
        for name, R in groups.items():
            r0 = R[0]
            n = f'{name:34s} [{len(R)}]'
            if 'probe' in r0 and 'default' in r0:
                rem = [100 * (1 - r['probe']['error'] / r['default']) for r in R]
                print(f"{n} probe {ms([r['probe']['error'] for r in R])} default {r0['default']:.4f} "
                      f"removed {ms(rem)}%  width {r0.get('width', 256)}")
            elif 'B_attribution' in r0:
                B = lambda k, m: [r['B_attribution'][k][m] for r in R]  # noqa: E731
                A3 = np.array([r['A_availability_r2']['predictor_window_3f'] for r in R]).mean(0)
                A9 = np.array([r['A_availability_r2']['probe_window_9f'] for r in R]).mean(0)
                names = r0['theta_names']
                print(f"{n} A R² θ | 3 frames {dict(zip(names, [round(float(x), 2) for x in A3]))} | 9 frames "
                      f"{dict(zip(names, [round(float(x), 2) for x in A9]))}")
                print(f"{'':39s} B resid: R²|x {ms(B('resid', 'r2_given_x'))}  θ-gain "
                      f"{ms(B('resid', 'theta_gain'))} (shuf {ms(B('resid', 'theta_gain_shuffled'))})"
                      f" | truth θ-gain {ms(B('truth', 'theta_gain'))} | share of θ effect still in "
                      f"error {ms([r['B_resid_share_of_theta_effect'] for r in R])}")
                if 'C_erasure' in r0:
                    C = lambda m: [r['C_erasure'][m] for r in R]  # noqa: E731
                    print(f"{'':39s} C erase θ: err x{ms(C('rel_theta_erased'))} vs random "
                          f"x{ms(C('rel_random_erased'))} | linear R² after "
                          f"{np.round(np.mean(C('linear_r2_after'), 0), 2).tolist()} MLP R² after "
                          f"{np.round(np.mean(C('mlp_r2_after'), 0), 2).tolist()}")
                    st = {k: ms([r['D_steering'][k]['ratio'] for r in R]) for k in names}
                    print(f"{'':39s} D steering ratio (1 = carried forward, 0 = dropped) {st}")
            elif 'oracle' in r0 and 'control' in r0:
                print(f"{n} 5-step rel: control {ms([r['control']['rel_k_vs_original'] for r in R])} "
                      f"probe {ms([r['probe']['rel_k_vs_original'] for r in R])} oracle "
                      f"{ms([r['oracle']['rel_k_vs_original'] for r in R])} | uses θ (probe) "
                      f"{ms([r['probe']['uses_theta_k']['mean'] for r in R])}")
            else:
                print(f'{n} (unrecognised keys: {list(r0)[:8]})')


if __name__ == '__main__':
    main()

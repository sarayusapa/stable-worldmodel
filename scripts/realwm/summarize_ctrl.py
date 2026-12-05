"""Summarise controls.py outputs (runs/realwm/ctrl2/<name>_s<seed>.json), mean +- sd over seeds."""
import glob
import json
import re
import sys
from collections import defaultdict

import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else 'runs/realwm/ctrl2'
runs = defaultdict(list)
for f in sorted(glob.glob(f'{D}/*_s[0-9].json')):
    runs[re.sub(r'_s\d\.json$', '', f.split('/')[-1])].append(json.load(open(f)))


def ms(vals):
    v = np.array(vals, float)
    return f'{v.mean():.4f}±{v.std():.4f}' if len(v) > 1 else f'{v.mean():.4f}'


def get(name, fn):
    return [fn(r) for r in runs.get(name, [])]


TASKS = ['pendulum', 'cartpole', 'reacher']
print('== main: probe error (default) [n seeds] | train error | scale R2 | ratio R2')
for t in TASKS:
    for m in ['lewm', 'dinowm', 'pixels', 'pixels32', 'lewmrand', 'lewmshuf']:
        n = f'{m}_{t}'
        if n not in runs:
            continue
        rr = runs[n]
        print(f"{n:22s} {ms(get(n, lambda r: r['probe']['error']))} ({rr[0]['default']:.4f}) [{len(rr)}]"
              f" | train {ms(get(n, lambda r: r['probe'].get('train_error', np.nan)))}"
              f" | scale {ms(get(n, lambda r: r['probe']['r2_split']['scale']))}"
              f" | ratio {ms(get(n, lambda r: r['probe']['r2_split']['ratios']))}")
print('\n== dummy parameter: median value | IQR width | max |corr| | error vs normal')
for t in TASKS:
    for m in ['lewm', 'dinowm']:
        n = f'{m}_{t}'
        if n in runs and 'dummy' in runs[n][0]:
            print(f"{n:22s} {ms(get(n, lambda r: r['dummy']['value_median']))} | "
                  f"{ms(get(n, lambda r: r['dummy']['value_iqr'][1] - r['dummy']['value_iqr'][0]))} | "
                  f"{ms(get(n, lambda r: max(abs(v) for v in r['dummy']['corr_with_real_log_theta'].values())))} | "
                  f"{ms(get(n, lambda r: r['dummy']['error']))} vs {ms(get(n, lambda r: r['probe']['error']))}")
print('\n== passive vs pushed (LeWM): error (default) | scale R2 probe/fit | ratio R2 probe/fit')
for t in TASKS:
    for p in ['passive', 'random']:
        n = f'lewm_{t}_kick_{p}'
        if n in runs:
            print(f"{n:30s} {ms(get(n, lambda r: r['probe']['error']))} ({runs[n][0]['default']:.4f}) | "
                  f"{ms(get(n, lambda r: r['probe']['r2_split']['scale']))} / {runs[n][0]['best_fit']['r2_split']['scale']:.2f} | "
                  f"{ms(get(n, lambda r: r['probe']['r2_split']['ratios']))} / {runs[n][0]['best_fit']['r2_split']['ratios']:.2f}")
print('\n== context length (probe error)')
for t in TASKS:
    for m in ['lewm', 'dinowm']:
        row = [f"k{k}={ms(get(f'{m}_{t}_ctx{k}', lambda r: r['probe']['error']))}" for k in (1, 2, 4)]
        row.append(f"k8={ms(get(f'{m}_{t}', lambda r: r['probe']['error']))}")
        print(f'{m}_{t:10s}', ' '.join(row), f"default {runs[f'{m}_{t}'][0]['default']:.4f}")
print('\n== theta outside training range (LeWM): in-range probe/default | OOD probe/default/true | OOD R2')
for t in TASKS:
    n = f'lewm_{t}_oodeval'
    if n in runs:
        k = list(runs[n][0]['extra_eval'])[0]
        print(f"{t:10s} in {ms(get(n, lambda r: r['probe']['error']))}/{runs[n][0]['default']:.4f} | OOD "
              f"{ms(get(n, lambda r: r['extra_eval'][k]['probe']))}/{runs[n][0]['extra_eval'][k]['default']:.4f}/"
              f"{runs[n][0]['extra_eval'][k]['true_theta']:.4f} | R2 "
              f"{ {a: round(float(np.mean(get(n, lambda r: r['extra_eval'][k]['r2_log_theta'][a]))), 2) for a in runs[n][0]['theta_names']} }")
print('\n== unmodelled physics (LeWM): probe | default | true theta | best fit  (clean probe for reference)')
for t in TASKS:
    for u in ['friction', 'lag', 'gear']:
        n = f'lewm_{t}_un_{u}'
        if n in runs:
            r0 = runs[n][0]
            print(f"{t:9s} {u:9s} {ms(get(n, lambda r: r['probe']['error']))} | {r0['default']:.4f} | "
                  f"{r0['true_theta']:.4f} | {r0['best_fit']['error']:.4f}  "
                  f"(R2 {ms(get(n, lambda r: np.mean(list(r['probe']['r2_log_theta'].values()))))})")
print('\n== corrupted video (LeWM): clean | noise20 | drop20 (probe error)')
for t in TASKS:
    print(f"{t:10s}", ' | '.join(ms(get(n, lambda r: r['probe']['error'])) for n in
                                   (f'lewm_{t}', f'lewm_{t}_noise20', f'lewm_{t}_drop20')))
print('\n== multi-step rollout (LeWM, seed mean): horizon 1/3/7  default | probe | true')
for t in TASKS:
    n = f'lewm_{t}'
    if 'rollout' in runs[n][0]:
        f = lambda key: [float(np.mean([r['rollout'][key][h] for r in runs[n]])) for h in (0, 2, 6)]  # noqa: E731
        print(f"{t:10s} default {np.round(f('default'), 3)} | probe {np.round(f('probe'), 3)} | true {np.round(f('true_theta'), 3)}")
print('\n== data scale (LeWM, frozen WM): n_train -> test error | train error')
for t in TASKS:
    row = []
    for ntr in (480, 1000, 2000, 4480):
        n = f'lewm_{t}_n{ntr}'
        if n in runs:
            row.append(f"{ntr}: {ms(get(n, lambda r: r['probe']['error']))} / {ms(get(n, lambda r: r['probe']['train_error']))}")
    print(f'{t:10s}', ' | '.join(row))

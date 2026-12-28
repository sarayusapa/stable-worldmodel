"""Headline numbers from the Dec 28 pod (runs/pod3/realwm, synced from the pod). Mean over seeds found.

  python3 runs/pod3_summary.py [results_dir]
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), 'pod3/realwm')


def load(pat):
    out = defaultdict(list)  # key without seed -> list of dicts
    for f in sorted(glob.glob(os.path.join(D, pat))):
        k = re.sub(r'_s\d+', '', os.path.basename(f)[:-5])
        try:
            out[k].append(json.load(open(f)))
        except Exception:
            pass
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float('nan')


def hdr(t):
    print(f'\n## {t}')


hdr('θ fix (theta_cond, 5-step error rel. to no-θ model; <1 better)')
for k, ds in load('tc_save/*.json').items():
    r = {v: mean([d[v]['rel_k_vs_original'] for d in ds]) for v in ('control', 'probe', 'oracle')}
    print(f'- {k} (n={len(ds)}): control {r["control"]:.2f}, probe {r["probe"]:.2f}, oracle {r["oracle"]:.2f}')

hdr('Label-free probe (% of default-physics error removed)')
for k, ds in load('pod3/ctrl_*.json').items():
    rem = mean([100 * (1 - d['probe']['error'] / d['default']) for d in ds])
    print(f'- {k} (n={len(ds)}): {rem:.1f}% removed')

hdr('R9 where θ is lost (% removed by the probe on each predictor layer / rollout step)')
for k, ds in load('r9_where/*.json').items():
    L = {l: mean([d['layers'][l]['probe_removed_pct'] for d in ds]) for l in ds[0]['layers']}
    Rr = {r: mean([d['rollout'][r]['probe_removed_pct'] for d in ds]) for r in ds[0]['rollout']}
    print(f'- {k} (n={len(ds)}): layers ' + ' '.join(f'{l} {v:.0f}' for l, v in L.items())
          + ' | rollout k ' + ' '.join(f'{r}:{v:.0f}' for r, v in Rr.items()))

for name, pat in (('R10 counterfactuals (θ x0.5 / x2)', 'r10_cf/*.json'), ('R10 counterfactuals x0.25 / x4', 'r10_cf_big/*.json')):
    hdr(name + ': cosine of predicted vs true change, sign agreement, error')
    for k, ds in load(pat).items():
        s = ' | '.join(f'{v} cos {mean([d["variants"][v]["cos"]["mean"] for d in ds]):.2f} sign '
                       f'{mean([d["variants"][v]["sign"]["mean"] for d in ds]):.2f} err '
                       f'{mean([d["variants"][v]["cf_err"]["mean"] for d in ds]):.3f}' for v in ('frozen', 'probe', 'oracle'))
        print(f'- {k} (n={len(ds)}): {s}')

for name, pat in (('R11 mid-episode switch (5-step)', 'r11_switch/*.json'), ('R11 switch, 10-step', 'r11_switch_h10/*.json')):
    hdr(name + ': prediction error once the window has refilled; θ tracking error of the switched parameter')
    for k, ds in load(pat).items():
        p = {v: mean([d['prediction_after_window_refills'][v] for d in ds]) for v in ds[0]['prediction_after_window_refills']}
        tr = ds[0]['tracking']
        trk = {o: mean([d['tracking'][o]['rel_err_switched_param'] for d in ds]) for o in ('-1', '1', '4', '8', '16') if o in tr}
        print(f'- {k} (n={len(ds)}): ' + ', '.join(f'{v} {x:.3f}' for v, x in p.items())
              + ' | tracking rel err at step ' + ' '.join(f'{o}:{x:.2f}' for o, x in trk.items()))

hdr('R16 unfamiliar physics flag (episode AUROC: out-of-range θ)')
for k, ds in load('r16_flag/*.json').items():
    a = {s: mean([d['auroc_episode'][s] for d in ds]) for s in ds[0]['auroc_episode']}
    print(f'- {k} (n={len(ds)}): ' + ', '.join(f'{s} {x:.2f}' for s, x in a.items()))
hdr('Probe on unmodelled-physics episodes (extra_eval)')
for k, ds in load('pod3/ctrlun_*.json').items():
    print(f'- {k}: ' + json.dumps(ds[0].get('extra_eval', {}))[:400])
hdr('R16 flag on physics the solver does not model (episode AUROC)')
for k, ds in load('r16_unmodelled/*.json').items():
    a = {s: mean([d['auroc_episode'][s] for d in ds]) for s in ds[0]['auroc_episode']}
    print(f'- {k} (n={len(ds)}): ' + ', '.join(f'{s} {x:.2f}' for s, x in a.items()))


def plan_line(ds):
    res = ds[0]['results']
    vs = [v for v in res if '_minus_' not in v]
    s = ', '.join(f'{v} {mean([d["results"][v]["closed"]["success"] for d in ds]):.2f}' for v in vs if 'closed' in res[v])
    diffs = [v for v in res if '_minus_' in v and 'closed' in res[v]]
    s += ' | ' + ', '.join(f'{v} {mean([d["results"][v]["closed"]["mean"] for d in ds]):+.2f}'
                           f'{"*" if all(d["results"][v]["closed"]["sig"] for d in ds) else ""}' for v in diffs)
    return s


for name, pat in (('Planning (LeWM retrained; closed-loop success)', 'pod3_wmplan/*.json'),
                  ('Planning out of range x0.25-4', 'pod3_plan_ood/*.json'),
                  ('Planning with a 2-step probe context', 'pod3_plan_ctx2/*.json'),
                  ('R11 planning after a switch', 'r11_plan/*.json'),
                  ('Re-plan interval sweep', 'replan/*.json'),
                  ('R13 planning with aux-loss models', 'r13_plan/*.json')):
    hdr(name + ' (* = CI excludes 0 in every seed)')
    for k, ds in load(pat).items():
        try:
            print(f'- {k} (n={len(ds)}): {plan_line(ds)}')
        except Exception as e:
            print(f'- {k}: {e!r}')

hdr('R12 hierarchy (success; seg_reached; feasible; median final position error)')
for k, ds in load('r12_hier/*.json').items():
    for v in ds[0]['results']:
        r = ds[0]['results'][v]
        if '_minus_' in v:
            print(f'    {k} {v}: {mean([d["results"][v]["mean"] for d in ds]):+.2f}{"*" if all(d["results"][v]["sig"] for d in ds) else ""}')
        else:
            g = lambda f: mean([d['results'][v][f] for d in ds])  # noqa: E731
            print(f'- {k} {v} (n={len(ds)}): success {g("success"):.2f}, seg {g("seg_reached") if r["seg_reached"] is not None else float("nan"):.2f}, '
                  f'feasible {g("feasible") if r["feasible"] is not None else float("nan"):.2f}, pos err {g("pos_err_median"):.4f}')

hdr('R13 / R14 aux losses (5-step error rel. to the original model; imagined-rollout θ R²)')
for k, ds in load('r13_aux/*.json').items():
    print(f'- {k} (n={len(ds)}): rel 1-step {mean([d["trained"]["rel_1step"] for d in ds]):.3f}, '
          f'rel 5-step {mean([d["trained"]["rel_5step"] for d in ds]):.3f}, imagined R² '
          + ', '.join(f'{kk} {mean([d["trained"]["imagined"][kk] if not isinstance(d["trained"]["imagined"][kk], dict) else mean(list(d["trained"]["imagined"][kk].values())) for d in ds]):.2f}'
                      for kk in ds[0]['trained']['imagined']))

hdr('R15 active identification')
for k, ds in load('r15_active/*.json').items():
    print(f'- {k} (n={len(ds)}): ' + json.dumps({kk: vv for kk, vv in ds[0].items() if kk in ('summary', 'results')})[:600])

hdr('PushT-Slide (R17)')
for f in sorted(glob.glob(os.path.join(D, 'pusht/*.json'))):
    print(f'- {os.path.basename(f)}')

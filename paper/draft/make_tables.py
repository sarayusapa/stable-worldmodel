"""All run numbers as LaTeX tables for the working draft, read straight from runs/.

  .venv/bin/python paper/draft/make_tables.py   -> paper/draft/tables.tex

Cell format: mean [min, max] over seeds (n = 3 unless marked).
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'figures', 'results'))
import make_results as M  # noqa: E402

T, TN, load, stat, removed = M.TASKS, M.TNAME, M.load, M.stat, M.removed
OUT = []


def cell(vals, d=1, scale=1.0):
    m, lo, hi, n = stat([None if v is None else v * scale for v in vals])
    if n == 0:
        return '--'
    s = f'{m:.{d}f}'
    if n > 1:
        s += f' {{\\tiny[{lo:.{d}f}, {hi:.{d}f}]}}'
    if n not in (0, 3):
        s += f'$^{{n={n}}}$'
    return s


def table(caption, label, head, rows, align=None):
    align = align or 'l' + 'c' * (len(head) - 1)
    OUT.append('\\begin{table}[H]\n\\centering\n\\scriptsize\n'
               f'\\caption{{{caption}}}\n\\label{{{label}}}\n'
               f'\\begin{{tabular}}{{{align}}}\n\\toprule\n' + ' & '.join(head) + ' \\\\\n\\midrule\n')
    for r in rows:
        OUT.append('\\midrule\n' if r == '---' else ' & '.join(r) + ' \\\\\n')
    OUT.append('\\bottomrule\n\\end{tabular}\n\\end{table}\n\n')


def sec(title):
    OUT.append(f'\\subsection*{{{title}}}\n')


# 1. readable
sec('Readable: \\% of default-physics error removed')
rows = []
for m, pm, ctrls in M.READ:
    kinds = {k: p for p, k in ctrls}
    for kind, pat in [('trained', pm), ('scrambled time', kinds.get('scrambled')),
                      ('untrained', kinds.get('untrained')), ('', kinds.get('model'))]:
        if not pat:
            continue
        R = {t: load(pat.format(t=t)) for t in T}
        if not any(R.values()):
            continue
        name = m if kind in ('trained', '') else f'\\quad {kind}'
        rows.append([name] + [cell([removed(r) for r in R[t]]) for t in T])
table('Probe, \\% of default-physics error removed on held-out episodes (higher is better). '
      'Negative = worse than default physics.', 'tab:d-readable', ['Model'] + [TN[t] for t in T], rows)

# 2. context
sec('Probe context length')
rows = []
for m, pk, p8 in M.CTX_MODELS:
    for k in (1, 2, 4, 8):
        R = {t: load(p8.format(t=t)) if k == 8 else load(pk.format(t=t, k=k)) for t in T}
        if any(R.values()):
            rows.append([f'{m}, {k} step{"s" if k > 1 else ""}'] + [cell([removed(r) for r in R[t]]) for t in T])
    rows.append('---')
table('\\% of default error removed when the probe sees $k$ transitions (8 = main setting).',
      'tab:d-ctx', ['Model, context'] + [TN[t] for t in T], rows[:-1])

# 3. width
sec('Probe width (LeWM)')
rows = []
for m, lab in [('lewm', 'LeWM'), ('lewmrand', 'untrained LeWM')]:
    for w in (16, 64, 256, 1024, 4096):
        R = {t: load(f'ctrl2/{m}_{t}_s*.json') if w == 256 else load(f'width/{m}_{t}_w{w}_s*.json') for t in T}
        rows.append([f'{lab}, width {w}'] + [cell([removed(r) for r in R[t]]) for t in T])
table('\\% of default error removed against probe hidden width (256 = main).', 'tab:d-width',
      ['Model, width'] + [TN[t] for t in T], rows)

# 4. layers
sec('Layer-wise V-JEPA 2-L (encoder tokens only)')
rows = [[f'layer {L}'] + [cell([removed(r) for r in load(f'pod2/layer_vjepa2_l_L{L:02d}_{t}_s*.json')]) for t in T]
        for L in (4, 8, 12, 16, 20, 24)]
table('\\% of default error removed, probe on V-JEPA 2-L encoder tokens at each depth (no predictor term).',
      'tab:d-layers', ['Layer (of 24)'] + [TN[t] for t in T], rows)

# 5. attribution
sec('Attribution: does $\\theta$ explain the predictor\'s error?')
rows = []
for m, pat in M.ATTR:
    R = {t: load(pat.format(t=t)) for t in T}
    if not any(R.values()):
        continue
    rows.append([m] + [cell([r['B_attribution']['resid']['theta_gain'] for r in R[t]], scale=100) + ' / ' +
                       cell([r['B_attribution']['resid']['theta_gain_shuffled'] for r in R[t]], scale=100)
                       for t in T])
table('\\% of the frozen predictor\'s error explained by $\\theta$ beyond its own input: true $\\theta$ / '
      '$\\theta$ of another episode (control).', 'tab:d-attr', ['Model'] + [TN[t] for t in T], rows,
      align='lccc')

# 6. steering
sec('Steering: push along $\\theta$ vs a random direction')
rows = []
for m in ('lewm', 'pldm'):
    for t in T:
        R = load(f'use_v3/{m}_{t}_s*.json')
        if not R:
            continue
        for p in R[0]['D_steering']:
            rows.append([f"{'LeWM' if m == 'lewm' else 'PLDM'}, {TN[t]}, {p.replace('_', ' ')}",
                         cell([r['D_steering'][p]['carry_theta'] for r in R], 2),
                         cell([r['D_steering'][p]['carry_random_mean'] for r in R], 2)])
table('Share of a one-sd latent shift carried into the next prediction.', 'tab:d-steer',
      ['Model, task, parameter', 'along $\\theta$', 'random (20 draws)'], rows)

# 7. fix
sec('$\\theta$ fix: 5-step and 1-step error relative to the original model')
rows = []
for name, pat in M.FIX_ARCH:
    for t in T:
        R = load(pat.format(t=t))
        if not R:
            continue
        beats = sum(r['probe']['control_minus_this_k']['sig'] and r['probe']['control_minus_this_k']['mean'] > 0
                    for r in R)
        uses = sum(r['probe']['uses_theta_k']['sig'] and r['probe']['uses_theta_k']['mean'] > 0 for r in R)
        rows.append([f'{name}, {TN[t]}'] +
                    [cell([r[v]['rel_k_vs_original'] for r in R], 2) for v in ('control', 'probe', 'oracle')] +
                    [cell([r[v]['rel_1step_vs_original'] for r in R], 2) for v in ('control', 'probe')] +
                    [f'{beats}/{len(R)}', f'{uses}/{len(R)}'])
    rows.append('---')
table('Error after fine-tuning divided by the original model (below 1 is better). '
      '``beats\'\': probe $\\theta$ significantly better than no-$\\theta$ fine-tune (5-step, bootstrap). '
      '``uses\'\': $\\theta$ from another episode significantly worse.', 'tab:d-fix',
      ['Model, task', 'no $\\theta$ (5)', 'probe (5)', 'true (5)', 'no $\\theta$ (1)', 'probe (1)', 'beats', 'uses'],
      rows[:-1])

# 8. planning
sec('Planning through the world model (success rate, executed in MuJoCo)')
PL = [('LeWM', 'in range', 'wmplan/{t}_s*.json'), ('LeWM', 'out of range', 'wmplan_ood/{t}_s*.json'),
      ('LeWM', 'probe ctx 2', 'wmplan_ctx/{t}_ctx2_s*.json'), ('LeWM', 'probe ctx 4', 'wmplan_ctx/{t}_ctx4_s*.json'),
      ('LeWM', '$\\theta$-model seeds 1,2', 'wmplan_tcseeds/{t}_tc*_s*.json'),
      ('PLDM', 'in range', 'wmplan_pldm/{t}_s*.json'), ('PLDM', 'out of range', 'wmplan_pldm_ood/{t}_s*.json'),
      ('PLDM', 'probe ctx 2', 'wmplan_pldm_ctx/{t}_ctx2_s*.json'),
      ('PLDM', 'probe ctx 4', 'wmplan_pldm_ctx/{t}_ctx4_s*.json'),
      ('PLDM', '$\\theta$-model seeds 1,2', 'wmplan_pldm_tcseeds/{t}_tc*_s*.json')]
for mode, mname in [('closed', 're-plan every step'), ('open', 'open loop')]:
    rows = []
    for m, setting, pat in PL:
        for t in T:
            R = load(pat.format(t=t))
            if not R:
                continue
            rows.append([f'{m}, {setting}, {TN[t]}'] +
                        [cell([r['results'][v][mode]['success'] for r in R if v in r['results']], 2)
                         for v in ('frozen', 'control', 'probe', 'oracle')])
        rows.append('---')
    table(f'Planning success, {mname} (100 episodes per run). Context rows report only the probe-conditioned '
          'model where the others were not re-run.', f'tab:d-plan-{mode}',
          ['Model, setting, task', 'frozen', 'no $\\theta$', 'probe $\\theta$', 'true $\\theta$'], rows[:-1])

# 9. real video
sec('Real video (PhysVid friction, test3 clips)')
BE = os.path.join(M.ROOT, 'runs', 'bench')
enc = [('Pixels', 'physvid_tc_rand/pixels'), ('LeWM', 'omen/physvid_tc_rand/lewm'),
       ('PLDM', 'omen/physvid_tc_rand/pldm'), ('Dreamer', 'omen/physvid_tc_rand/dreamer'),
       ('DINOv2-S', 'physvid_tc_rand/dinov2_s'), ('Sup. ViT-B', 'physvid_tc_rand/supvit_b'),
       ('V-JEPA 2-L', 'physvid_tc_rand/vjepa2_l'), ('V-JEPA 2-H', 'physvid_tc_rand/vjepa2_h'),
       ('V-JEPA 2-G', 'physvid_tc_rand/vjepa2_g')]
rows = []
for m, pre in enc:
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(BE, pre + '_s*.json')))]
    if not R:
        continue
    per = ', '.join(f"{100 * (r['probe']['rel_vs_none'] - 1):+.0f}{'*' if r['probe']['none_minus_this']['sig'] else ''}"
                    for r in R)
    rows.append([m, cell([r['probe_vs_track_logk_corr_test'] for r in R], 2),
                 cell([r['probe']['rel_vs_none'] for r in R], 2), per])
table('Random 50/50 clip split. Corr: probe $\\log k$ vs tracked $\\log k$ on held-out clips. '
      'Prediction error with probe $k$ divided by error without; per seed in \\% (* = significant).',
      'tab:d-real', ['Encoder', 'corr', 'err ratio', 'per seed (\\%)'], rows)

open(os.path.join(HERE, 'tables.tex'), 'w').write(''.join(OUT))
print('wrote tables.tex', len(OUT))

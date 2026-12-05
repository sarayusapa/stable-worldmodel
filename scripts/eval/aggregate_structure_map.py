"""Summarise structure_map.py result JSONs (one per job) into plain text.

Usage: python scripts/eval/aggregate_structure_map.py runs/r1/*.json

Per job: solver-level sources, per-condition substitution, Path A vs
persistence, R^2 (raw theta and dynamics ratios), probe saturation. Where
per-window values exist, paired bootstrap 95% CIs are reported for
  probe vs probe_shuffled  (does the inferred theta carry episode info?)
  physwm vs posthoc        (does grounding change the representation?)
  probe vs nominal         (does inference beat not inferring?)
"""

import json
import sys
from pathlib import Path

import numpy as np


def boot_ci(d, n=4000, seed=0):
    d = np.asarray(d, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(
        np.percentile(means, 97.5))


def fmt_ci(t):
    m, lo, hi = t
    sig = '*' if (lo > 0 or hi < 0) else ' '
    return f'{m:+.4f} [{lo:+.4f}, {hi:+.4f}]{sig}'


def pw(d, *keys):
    for k in keys:
        if d is None or k not in d:
            return None
        d = d[k]
    return d


def g(x, f='.4f'):
    return 'n/a' if x is None else format(x, f)


def job(path):
    d = json.load(open(path))
    m, sv, cs = d['meta'], d['solver'], d['conditions']
    lines = [f'## {Path(path).stem}',
             f'- cell: drag={m.get("drag_exponent")} contact={m.get("contact_exponent")}'
             f' episodes={m["episodes"]} seed={m["seed"]} objective={m["objective"]}'
             f' tactile={not m.get("no_tactile", False)} alpha={m["alpha"]}'
             f' probe_hidden={m["probe_hidden"]} ({m["seconds"] / 60:.0f} min)']
    sub = sv['substitution']
    lines.append(
        '- solver (query, real s_next): persistence {} | true {} | nominal {} '
        '| oracle_context {} | oracle_query {} | adequacy_gap {} (context {})'.format(
            g(sv['persistence']['mean']), g(sub['true']['mean']),
            g(sub['nominal']['mean']), g(sub['oracle_context']['mean']),
            g(sub['oracle_query']['mean']), g(sv['adequacy_gap'], '.3f'),
            g(sv.get('adequacy_gap_context'), '.3f')))
    nominal_pw = pw(sub, 'nominal', 'per_window')
    for lab, c in cs.items():
        s = c['substitution']
        p = c['prediction']
        r2 = c['r2']
        lines.append(
            f'- [{lab}] probe {g(s["probe"]["mean"])} vs shuffled '
            f'{g(s["probe_shuffled"]["mean"])} (win {c["win_rate_vs_shuffled"]:.2f})'
            f' | pathA {g(p["path_a_query_vs_dataset"])} vs persist '
            f'{g(p["persistence_query_vs_dataset"])}')
        dec, own = r2['decodable'], r2['own_probe']
        if 'contact_stiffness' not in dec:  # non-PokeWorld: generic names
            lines.append('    - R2 decodable ' + ' '.join(
                f'{n} {g(v, ".2f")}' for n, v in dec.items())
                + ' || own probe ' + ' '.join(
                f'{n} {g(v, ".2f")}' for n, v in own.items()))
            dec = None
        dd, od = r2['decodable_dyn'], r2['own_probe_dyn']
        if dec is not None: lines.append(
            '    - R2 decodable m/k/c {}/{}/{} ; k/m {} c/m {} || own probe m/k/c '
            '{}/{}/{} ; k/m {} c/m {}'.format(
                *(g(dec.get(n), '.2f') for n in ('mass', 'contact_stiffness', 'drag')),
                g(dd.get('stiffness_over_mass'), '.2f'), g(dd.get('drag_over_mass'), '.2f'),
                *(g(own.get(n), '.2f') for n in ('mass', 'contact_stiffness', 'drag')),
                g(od.get('stiffness_over_mass'), '.2f'), g(od.get('drag_over_mass'), '.2f')))
        ts = c.get('theta_probe_stats')
        if ts:
            lines.append('    - probe theta std (sat%): ' + ', '.join(
                f'{n} {v["std"]:.3g} ({100 * v["frac_saturated"]:.0f}%)'
                for n, v in ts.items()))
        tb = c.get('teacher')
        if tb:
            for part in ('all', 'sensitive'):
                t = tb[part]
                lines.append(
                    f'    - teacher [{part}] theta-signal slope/corr/R2: '
                    f'pathA {t["theta_signal_slope_path_a"]:.3f}/'
                    f'{t["theta_signal_corr_path_a"]:.3f}/'
                    f'{t["theta_signal_r2_path_a"]:.2f} | probe '
                    f'{t["theta_signal_slope_probe"]:.3f}/'
                    f'{t["theta_signal_corr_probe"]:.3f}/'
                    f'{t["theta_signal_r2_probe"]:.2f} | rmse pathA '
                    f'{t["rmse_path_a"]:.4f} nominal {t["rmse_nominal"]:.4f} '
                    f'probe {t["rmse_probe"]:.4f} (theta effect '
                    f'{t["theta_effect_rms"]:.4f})')
        at = c.get('attention')
        if at:
            lines.append(
                f'    - attention on contact frames {at["attn_mass_on_contact_frames"]:.3f}'
                f' vs base rate {at["contact_frame_base_rate"]:.3f} (entropy '
                f'{at["mean_entropy"]:.2f}/{at["uniform_entropy"]:.2f})')
        for K, row in (c.get('refine') or {}).items():
            pa, pn = row['probe']['per_window'], row['nominal']['per_window']
            lines.append(
                f'    - refine K={K}: probe-init {row["probe"]["mean"]:.4f} vs '
                f'nominal-init {row["nominal"]["mean"]:.4f}; nominal-init - '
                f'probe-init: ' + fmt_ci(boot_ci(np.subtract(pn, pa))))
        a = pw(s, 'probe', 'per_window')
        b = pw(s, 'probe_shuffled', 'per_window')
        if a and b:
            lines.append('    - shuffled - probe: ' + fmt_ci(boot_ci(np.subtract(b, a))))
        if a and nominal_pw and len(a) == len(nominal_pw):
            lines.append('    - nominal - probe: ' + fmt_ci(boot_ci(np.subtract(nominal_pw, a))))
    a = pw(cs.get('posthoc'), 'substitution', 'probe', 'per_window')
    b = pw(cs.get('physwm'), 'substitution', 'probe', 'per_window')
    if a and b and len(a) == len(b):
        lines.append('- GROUNDING GAIN posthoc - physwm: ' + fmt_ci(boot_ci(np.subtract(a, b))))
    rp, rq = (cs.get('posthoc') or {}).get('refine'), (cs.get('physwm') or {}).get('refine')
    for K in (rp or {}):
        if rq and K in rq:
            x, y = rp[K]['probe']['per_window'], rq[K]['probe']['per_window']
            if len(x) == len(y):
                lines.append(f'- GROUNDING GAIN after refine K={K} (posthoc - physwm): '
                             + fmt_ci(boot_ci(np.subtract(x, y))))
    if a and b and len(a) == len(b):
        pass
    elif cs.get('posthoc') and cs.get('physwm'):
        lines.append('- GROUNDING GAIN posthoc - physwm (means): {:+.4f}'.format(
            cs['posthoc']['substitution']['probe']['mean']
            - cs['physwm']['substitution']['probe']['mean']))
    return '\n'.join(lines)


if __name__ == '__main__':
    files = sorted(sys.argv[1:])
    print('(* = 95% paired-bootstrap CI excludes 0; positive = first term worse)\n')
    for f in files:
        try:
            print(job(f), '\n')
        except Exception as e:  # keep going on partial files
            print(f'## {f}: could not parse ({e})\n')

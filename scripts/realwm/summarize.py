"""Plain-text summary of principle.py results (one block per WM x task)."""

import json
import sys
from pathlib import Path


def ci(b):
    return f"{b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}]{'*' if b['sig'] else ''}"


def fmt(d):
    return ', '.join(f'{k} {v:.2f}' for k, v in d.items())


def block(p):
    r = json.load(open(p))
    e0, e1, e2, e3 = (r['E0_solver'], r['E1_wm_quality'],
                      r['E2_readout_r2_log_theta'], r['E3_tracking'])
    out = [f"## {Path(p).stem}  (world model {r['wm']}, task {r['task']}, "
           f"{r['n_windows']['val']} test windows)"]
    out.append(f"- E0 equation: copy {e0['copy']:.4f} | default theta {e0['default']:.4f} "
               f"| true theta {e0['true']:.6f} | best fit from context {e0['best_fit_context']:.4f}")
    out.append(f"    best-fit R2 log theta: {fmt(e0['best_fit_r2_log_theta'])}; "
               f"best possible precision (8 steps): "
               + ', '.join(f'{k} +-{100 * v:.1f}%' for k, v in e0['crlb_std_log_theta_8steps'].items()))
    out.append(f"- E1 world model: Path A {e1['path_a']:.4f} vs copy {e1['copy']:.4f} "
               f"(ratio {e1['path_a_vs_copy']:.2f}); decoder floor {e1['decoder_floor']:.4f}")
    if 'decoder_floor_per_dim' in e1:
        out.append('    decoder floor per state dim: ' + fmt(e1['decoder_floor_per_dim']))
    out.append('- E2 theta readout R2 (log theta, linear):')
    for k, v in e2.items():
        out.append(f'    {k}: {fmt(v)}')
    out.append(f"- E3 Path A follows theta? corr {e3['path_a']['corr']:.3f}, slope "
               f"{e3['path_a']['slope']:.3f} (decoder floor corr "
               f"{e3['decoder_floor']['corr']:.3f}); theta effect {e3['theta_effect_rms']:.4f} "
               f"vs Path A error {e3['path_a_error_rms']:.4f}")
    if 'E3b_latent_tracking' in r:
        b = r['E3b_latent_tracking']
        out.append(f"- E3b decoder-free (latent space): corr {b['corr']:.3f}, slope {b['slope']:.3f}; "
                   f"theta effect {b['theta_effect_rms']:.4f} vs prediction error "
                   f"{b['prediction_error_rms']:.4f} (re-render noise {b['rerender_noise_rms']:.4f})")
    out.append('- E4 probe through the equation (error; default - probe; R2 log theta):')
    for k, v in r['E4_probe'].items():
        out.append(f"    {k}: {v['error']:.4f} (shuffled {v['shuffled']:.4f}); "
                   f"{ci(v['default_minus_probe'])}; {fmt(v['r2_log_theta'])}")
    out.append(f"    Path A target - data target: {ci(r['E4_path_a_minus_data'])}")
    if 'E4_paired_minus_old' in r:
        out.append(f"    paired latent probe - old latent probe: {ci(r['E4_paired_minus_old'])}")
    if 'E4_attn_minus_paired' in r:
        out.append(f"    attention probe - paired probe: {ci(r['E4_attn_minus_paired'])}")
    out.append('- E5 refinement (probe start vs default start):')
    for K, v in r['E5_refine'].items():
        out.append(f"    K={K}: {v['from_probe']:.4f} vs {v['from_default']:.4f}; "
                   f"default - probe {ci(v['default_init_minus_probe_init'])}")
    if 'E5_refine_attn' in r:
        out.append('    from the attention probe: ' + ', '.join(
            f'K={K} {v:.4f}' for K, v in r['E5_refine_attn'].items()))
    if 'E5_refine_paired' in r:
        out.append('    from the paired probe: ' + ', '.join(
            f'K={K} {v:.4f}' for K, v in r['E5_refine_paired'].items()))
    return '\n'.join(out)


if __name__ == '__main__':
    print('(* = 95% bootstrap CI excludes 0; errors: lower is better)\n')
    for p in sorted(sys.argv[1:]):
        if 'smoke' in p:
            continue
        try:
            print(block(p), '\n')
        except Exception as e:  # noqa: BLE001
            print(f'## {p}: could not parse ({e})\n')

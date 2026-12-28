# Job list for runs/pod3_sched.py, highest priority first. Re-read every 10 s: edit freely.
# Pod 3 (Dec 28): no omen, so PLDM uses the pod-2 checkpoints (uploaded from the Mac) and LeWM is
# retrained from scratch with the original recipe (runs/realwm_queue.sh: 30 epochs).
T = ['pendulum', 'cartpole', 'reacher']
P = '.venv/bin/python'
R = 'scripts/realwm'
ENV = 'export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log;'
CAPS = {'train': 4, 'vj': 1}
JOBS = []


def J(name, cmd, deps=(), out=None, group=None):
    """Every job is idempotent, so a fresh pod can re-run the whole list: finished work is skipped
    when its outputs exist (no done markers needed)."""
    import re as _r
    sd = _r.search(r'--save-dir (\S+)', cmd)
    if out:  # JSON-style output: write to .tmp, rename on success, skip if present
        need = f'[ -f {out} ]'
        if sd:  # the job also saves models other jobs load: skip only if those exist too
            need += f' && [ -f {sd.group(1)}/{"control.pt" if "r13_aux" in cmd else "oracle.pt"} ]'
        cmd = f'{need} && exit 0; mkdir -p $(dirname {out}); {cmd} --out {out}.tmp && mv {out}.tmp {out}'
    elif 'train_wm.py' in cmd:  # finished trainings are marked .complete
        d = _r.search(r'--out (\S+)', cmd).group(1)
        cmd = f'[ -f {d}/.complete ] && exit 0; {cmd} && touch {d}/.complete'
    elif 'extract.py' in cmd:  # features are written to .tmp then renamed
        f = _r.findall(r'mv \S+ (\S+\.npz)', cmd)[-1]
        cmd = f'[ -f {f} ] && exit 0; {cmd}'
    nice = '' if group == 'train' else 'renice -n 15 $$ >/dev/null;'  # trainings are the critical path
    JOBS.append({'name': name, 'cmd': ENV + nice + cmd, 'deps': list(deps), 'group': group})


def tcdir(m, t, s):
    return f'ckpt/realwm/tc_{m}_{t}' if s == 0 else f'ckpt/realwm/tc_{m}_{t}_s{s}'


def W(m, t):
    return f'--wm ckpt/realwm/{m}_{t} --feats feats/{m}_{t}.npz'


def wmdep(m, t):
    return [f'file:ckpt/realwm/pldm_{t}/.uploaded'] if m == 'pldm' else [f'train_lewm_{t}']


O = 'runs/realwm'
# 1. data
for t in T:
    J(f'gen_{t}', f'[ -f data/realwm/{t}.h5 ] && exit 0; {P} {R}/gen_dmc.py --task {t} --episodes 1000 --steps 50 '
      f'--out data/realwm/{t}.tmp.h5 && mv data/realwm/{t}.tmp.h5 data/realwm/{t}.h5')
for t in T:
    J(f'genood_{t}', f'[ -f data/realwm/{t}_ood.h5 ] && exit 0; {P} {R}/gen_dmc.py --task {t} --episodes 200 --theta-ood '
      f'--seed 77 --out data/realwm/{t}_ood.tmp.h5 && mv data/realwm/{t}_ood.tmp.h5 data/realwm/{t}_ood.h5')
J('pusht_check', f'{P} {R}/pusht_slide.py check')
# 2. LeWM training (longest chain: start first)
for t in T:
    J(f'train_lewm_{t}', f'{P} {R}/train_wm.py --kind lewm --data data/realwm/{t}.h5 --out ckpt/realwm/lewm_{t} --epochs 30',
      [f'gen_{t}'], group='train')


def prep(m):  # features, out-of-range features, θ model seed 0
    for t in T:
        J(f'ext_{m}_{t}', f'mkdir -p feats; {P} {R}/extract.py --wm ckpt/realwm/{m}_{t} --data data/realwm/{t}.h5 '
          f'--out feats/{m}_{t}.tmp.npz && mv feats/{m}_{t}.tmp.npz feats/{m}_{t}.npz', [f'gen_{t}'] + wmdep(m, t))
        J(f'extood_{m}_{t}', f'{P} {R}/extract.py --wm ckpt/realwm/{m}_{t} --data data/realwm/{t}_ood.h5 '
          f'--out feats/{m}_{t}_ood.tmp.npz && mv feats/{m}_{t}_ood.tmp.npz feats/{m}_{t}_ood.npz',
          [f'genood_{t}'] + wmdep(m, t))
    for t in T:
        tc(m, t, 0)


def tc(m, t, s):
    J(f'tc_{m}_{t}_s{s}', f'{P} {R}/theta_cond.py {W(m, t)} --seed {s} --save-dir {tcdir(m, t, s)}',
      [f'ext_{m}_{t}'], out=f'{O}/tc_save/{m}_{t}_s{s}.json')


def cheap(m, s, with_tc=True):  # probe sanity, R10, R11, R16, R9, use test
    for t in T:
        e = [f'ext_{m}_{t}']
        J(f'ctrl_{m}_{t}_s{s}', f'{P} {R}/controls.py --feats feats/{m}_{t}.npz --seed {s}', e,
          out=f'{O}/pod3/ctrl_{m}_{t}_s{s}.json')
        if with_tc:
            k = [f'tc_{m}_{t}_s{s}']
            J(f'r10_{m}_{t}_s{s}', f'{P} {R}/r10_cf.py --task {t} --data data/realwm/{t}.h5 {W(m, t)} '
              f'--tc-dir {tcdir(m, t, s)} --seed {s}', e + k, out=f'{O}/r10_cf/{m}_{t}_s{s}.json')
            J(f'r11_{m}_{t}_s{s}', f'{P} {R}/r11_switch.py --task {t} --data data/realwm/{t}.h5 {W(m, t)} '
              f'--tc-dir {tcdir(m, t, s)} --seed {s}', e + k, out=f'{O}/r11_switch/{m}_{t}_s{s}.json')
        J(f'r16_{m}_{t}_s{s}', f'{P} {R}/r16_flag.py --feats feats/{m}_{t}.npz --ood feats/{m}_{t}_ood.npz --seed {s}',
          e + [f'extood_{m}_{t}'], out=f'{O}/r16_flag/{m}_{t}_s{s}.json')
        J(f'r9_{m}_{t}_s{s}', f'{P} {R}/r9_where.py {W(m, t)} --seed {s}', e, out=f'{O}/r9_where/{m}_{t}_s{s}.json')
        J(f'use_{m}_{t}_s{s}', f'{P} {R}/use_test.py --feats feats/{m}_{t}.npz --wm ckpt/realwm/{m}_{t} --seed {s}', e,
          out=f'{O}/pod3/use_{m}_{t}_s{s}.json')


def plan(m, t, s, tag, extra, deps=()):
    J(f'{tag}_{m}_{t}_s{s}', f'{P} {R}/wm_plan.py --task {t} {W(m, t)} --tc-dir {tcdir(m, t, 0)} --seed {s} {extra}',
      [f'ext_{m}_{t}', f'tc_{m}_{t}_s0'] + list(deps), out=f'{O}/{tag}/{m}_{t}_s{s}.json')


def R12(m, t, s, tag='', extra=''):  # one job per high level (runs in parallel; merge afterwards)
    for hl in ('wm', 'oracle', 'line', 'none'):
        J(f'r12_{m}_{t}{tag}_s{s}_{hl}', f'{P} {R}/r12_hier.py --task {t} {W(m, t)} --seed {s} --high {hl} {extra}',
          [f'ext_{m}_{t}'], out=f'{O}/r12_hier/{m}_{t}{tag}_s{s}_{hl}.json')


# 3. PLDM (same models as the paper), then LeWM (retrained)
prep('pldm')
cheap('pldm', 0)
prep('lewm')
cheap('lewm', 0)
for t in T:  # LeWM headline planning on the new models (paper: wmplan)
    plan('lewm', t, 0, 'pod3_wmplan', '')
# 7. new θ findings (Dec 28 pod): unfamiliar physics the solver does not model, stronger counterfactuals,
#    longer post-switch prediction, planning out of range / short context, PLDM active identification
for t in T:
    for u in ('friction', 'lag', 'gear'):
        J(f'genun_{t}_{u}', f'[ -f data/realwm/{t}_un_{u}.h5 ] && exit 0; {P} {R}/gen_dmc.py --task {t} --episodes 200 '
          f'--unmodelled {u} --seed 78 --out data/realwm/{t}_un_{u}.tmp.h5 && mv data/realwm/{t}_un_{u}.tmp.h5 data/realwm/{t}_un_{u}.h5')
for m in ('lewm', 'pldm'):
    for t in T:
        for u in ('friction', 'lag', 'gear'):
            f = f'feats/{m}_{t}_un_{u}'
            J(f'extun_{m}_{t}_{u}', f'{P} {R}/extract.py --wm ckpt/realwm/{m}_{t} --data data/realwm/{t}_un_{u}.h5 '
              f'--out {f}.tmp.npz && mv {f}.tmp.npz {f}.npz', [f'genun_{t}_{u}'] + wmdep(m, t))
            J(f'r16un_{m}_{t}_{u}_s0', f'{P} {R}/r16_flag.py --feats feats/{m}_{t}.npz --ood {f}.npz --seed 0',
              [f'ext_{m}_{t}', f'extun_{m}_{t}_{u}'], out=f'{O}/r16_unmodelled/{m}_{t}_{u}_s0.json')
        J(f'ctrlun_{m}_{t}_s0', f'{P} {R}/controls.py --feats feats/{m}_{t}.npz --seed 0 --extra-eval '
          + ' '.join(f'feats/{m}_{t}_un_{u}.npz' for u in ('friction', 'lag', 'gear')),
          [f'ext_{m}_{t}'] + [f'extun_{m}_{t}_{u}' for u in ('friction', 'lag', 'gear')], out=f'{O}/pod3/ctrlun_{m}_{t}_s0.json')
# 9. V-JEPA 2-L (the paper's 4th architecture): pooled features only (its patch-token θ fix needs a
#    ~26 GB/task token cache that doesn't fit this 50 GB disk), so: probe + unfamiliar-physics flag
#    (out of range and unmodelled). Starts after the LeWM trainings so it doesn't slow them.
J('vj_hf', '.venv/bin/hf download facebook/vjepa2-vitl-fpc64-256 --exclude "original/*"')
lewm_trained = [f'train_lewm_{t}' for t in T]
for t in T:
    up = [f'file:ckpt/realwm/vjepa2_l_{t}/.uploaded', 'vj_hf'] + lewm_trained
    for tag, d, g in (('', t, f'gen_{t}'), ('_ood', f'{t}_ood', f'genood_{t}')) + tuple(
            (f'_un_{u}', f'{t}_un_{u}', f'genun_{t}_{u}') for u in ('friction', 'lag', 'gear')):
        f = f'feats/vjepa2_l_{t}{tag}'
        J(f'ext_vjepa2_l_{t}{tag}', f'{P} {R}/extract.py --wm ckpt/realwm/vjepa2_l_{t} --data data/realwm/{d}.h5 '
          f'--out {f}.tmp.npz && mv {f}.tmp.npz {f}.npz', up + [g])
    F = f'feats/vjepa2_l_{t}.npz'
    for s in (0, 1, 2):
        J(f'ctrl_vjepa2_l_{t}_s{s}', f'{P} {R}/controls.py --feats {F} --seed {s}', [f'ext_vjepa2_l_{t}'],
          out=f'{O}/pod3/ctrl_vjepa2_l_{t}_s{s}.json', group='vj')
        J(f'r16_vjepa2_l_{t}_s{s}', f'{P} {R}/r16_flag.py --feats {F} --ood feats/vjepa2_l_{t}_ood.npz --seed {s}',
          [f'ext_vjepa2_l_{t}', f'ext_vjepa2_l_{t}_ood'], out=f'{O}/r16_flag/vjepa2_l_{t}_s{s}.json', group='vj')
    for u in ('friction', 'lag', 'gear'):
        J(f'r16un_vjepa2_l_{t}_{u}_s0', f'{P} {R}/r16_flag.py --feats {F} --ood feats/vjepa2_l_{t}_un_{u}.npz --seed 0',
          [f'ext_vjepa2_l_{t}', f'ext_vjepa2_l_{t}_un_{u}'], out=f'{O}/r16_unmodelled/vjepa2_l_{t}_{u}_s0.json', group='vj')

for m in ('lewm', 'pldm'):
    for t in T:
        J(f'r10big_{m}_{t}_s0', f'{P} {R}/r10_cf.py --task {t} --data data/realwm/{t}.h5 {W(m, t)} --tc-dir {tcdir(m, t, 0)} '
          f'--seed 0 --mults 0.25,4', [f'tc_{m}_{t}_s0'], out=f'{O}/r10_cf_big/{m}_{t}_s0.json')
        J(f'r11h10_{m}_{t}_s0', f'{P} {R}/r11_switch.py --task {t} --data data/realwm/{t}.h5 {W(m, t)} '
          f'--tc-dir {tcdir(m, t, 0)} --seed 0 --horizon 10', [f'tc_{m}_{t}_s0'], out=f'{O}/r11_switch_h10/{m}_{t}_s0.json')
        plan(m, t, 0, 'pod3_plan_ood', '--ood --theta-range 0.25,4')
    for t in T:
        plan(m, t, 0, 'pod3_plan_ctx2', '--ctx 2')
for t in T:
    J(f'r15_pldm_{t}_s0', f'{P} {R}/r15_active.py --task {t} {W("pldm", t)} --seed 0', [f'ext_pldm_{t}'],
      out=f'{O}/r15_active/pldm_{t}_s0.json')
# PushT-Slide: PLDM, out-of-range flag, where θ is lost, more seeds
J('pusht_gen_ood', '[ -f data/realwm/pusht_slide_ood.h5 ] && exit 0; '
  f'{P} {R}/pusht_slide.py gen --episodes 200 --theta-ood --seed 77 --out data/realwm/pusht_slide_ood.tmp.h5 && '
  'mv data/realwm/pusht_slide_ood.tmp.h5 data/realwm/pusht_slide_ood.h5', ['pusht_check'])
J('pusht_train_pldm', f'{P} {R}/train_wm.py --kind pldm --data data/realwm/pusht_slide.h5 --out ckpt/realwm/pldm_pusht_slide',
  ['pusht_gen'], group='train')
J('pusht_ext_pldm', f'{P} {R}/extract.py --wm ckpt/realwm/pldm_pusht_slide --data data/realwm/pusht_slide.h5 '
  '--out feats/pldm_pusht_slide.tmp.npz && mv feats/pldm_pusht_slide.tmp.npz feats/pldm_pusht_slide.npz', ['pusht_train_pldm'])
for m in ('lewm', 'pldm'):
    J(f'pusht_extood_{m}', f'{P} {R}/extract.py --wm ckpt/realwm/{m}_pusht_slide --data data/realwm/pusht_slide_ood.h5 '
      f'--out feats/{m}_pusht_slide_ood.tmp.npz && mv feats/{m}_pusht_slide_ood.tmp.npz feats/{m}_pusht_slide_ood.npz',
      [f'pusht_ext_{m}', 'pusht_gen_ood'])
    for s in (0, 1, 2):
        e = [f'pusht_ext_{m}']
        F = f'feats/{m}_pusht_slide.npz'
        if not (m == 'lewm' and s == 0):
            J(f'pusht_probe_{m}_s{s}', f'{P} {R}/controls.py --feats {F} --seed {s}', e, out=f'{O}/pusht/{m}_probe_s{s}.json')
            J(f'pusht_tc_{m}_s{s}', f'{P} {R}/theta_cond.py --wm ckpt/realwm/{m}_pusht_slide --feats {F} --seed {s} '
              f'--save-dir ckpt/realwm/tc_{m}_pusht_slide_s{s}', e, out=f'{O}/pusht/{m}_tc_s{s}.json')
            J(f'pusht_use_{m}_s{s}', f'{P} {R}/use_test.py --feats {F} --wm ckpt/realwm/{m}_pusht_slide --seed {s}', e,
              out=f'{O}/pusht/{m}_use_s{s}.json')
        J(f'pusht_r9_{m}_s{s}', f'{P} {R}/r9_where.py --wm ckpt/realwm/{m}_pusht_slide --feats {F} --seed {s}', e,
          out=f'{O}/pusht/{m}_r9_s{s}.json')
        J(f'pusht_r16_{m}_s{s}', f'{P} {R}/r16_flag.py --feats {F} --ood feats/{m}_pusht_slide_ood.npz --seed {s}',
          e + [f'pusht_extood_{m}'], out=f'{O}/pusht/{m}_r16_s{s}.json')

# 4. the expensive Round 3 runs, seed 0
for t in T:
    R12('lewm', t, 0)
for m in ('pldm', 'lewm'):
    for t in T:
        plan(m, t, 0, 'r11_plan', '--switch --variants frozen,probe_stale,probe,oracle')
for m in ('pldm', 'lewm'):
    for t in T:
        for c, a in (('none', '--loss none'), ('persistence_w1', '--loss persistence --weight 1'),
                     ('utilisation_w1', '--loss utilisation --weight 1')):
            J(f'r13_{m}_{t}_{c}_s0', f'{P} {R}/r13_aux.py {W(m, t)} {a} --seed 0 --save-dir ckpt/realwm/aux_{m}_{t}_{c}_s0',
              [f'ext_{m}_{t}'], out=f'{O}/r13_aux/{m}_{t}_{c}_s0.json')
for t in T:
    J(f'r15_lewm_{t}_s0', f'{P} {R}/r15_active.py --task {t} {W("lewm", t)} --seed 0', [f'ext_lewm_{t}'],
      out=f'{O}/r15_active/lewm_{t}_s0.json')
for t in T:
    R12('pldm', t, 0)
# R12 variant (added 23:20 UTC): seed-0 base runs saturate (~97-100% success, feedback hides θ errors),
# so the low level re-plans only every 5 steps and the success tolerance is halved
for m in ('lewm', 'pldm'):
    for t in T:
        R12(m, t, 0, '_ol', '--exec-every 5 --tol-scale 0.5 --episodes 50')
for m in ('pldm', 'lewm'):
    for t in T:
        for c in ('none', 'persistence_w1', 'utilisation_w1'):
            J(f'r13plan_{m}_{t}_{c}_s0', f'{P} {R}/wm_plan.py --task {t} {W(m, t)} --tc-dir ckpt/realwm/aux_{m}_{t}_{c}_s0 '
              f'--variants frozen,control --seed 0', [f'r13_{m}_{t}_{c}_s0'], out=f'{O}/r13_plan/{m}_{t}_{c}_s0.json')
for m in ('lewm', 'pldm'):
    for t in T:
        for h, r in ((20, 1), (20, 5), (20, 10), (20, 20), (10, 5), (10, 10)):
            J(f'replan_{m}_{t}_h{h}_r{r}_s0', f'{P} {R}/wm_plan.py --task {t} {W(m, t)} --tc-dir {tcdir(m, t, 0)} '
              f'--seed 0 --horizon {h} --replan-every {r}', [f'ext_{m}_{t}', f'tc_{m}_{t}_s0'],
              out=f'{O}/replan/{m}_{t}_h{h}_r{r}_s0.json')
for t in T:
    R12('lewm', t, 0, '_ood', '--ood --theta-range 0.25,4 --episodes 50')
    R12('lewm', t, 0, '_fric', '--unmodelled friction --episodes 50')
# 5. more seeds of the cheap runs (θ models for seeds 1, 2 first)
for s in (1, 2):
    for m in ('lewm', 'pldm'):
        for t in T:
            tc(m, t, s)
        cheap(m, s)
for s in (1, 2):
    for t in T:
        plan('lewm', t, s, 'pod3_wmplan', '')
# 6. PushT-Slide (R17), only if time is left
J('pusht_gen', '[ -f data/realwm/pusht_slide.h5 ] && exit 0; '
  f'{P} {R}/pusht_slide.py gen --episodes 1000 --out data/realwm/pusht_slide.tmp.h5 && '
  'mv data/realwm/pusht_slide.tmp.h5 data/realwm/pusht_slide.h5', ['pusht_check'])
J('pusht_train_lewm', f'{P} {R}/train_wm.py --kind lewm --data data/realwm/pusht_slide.h5 --out ckpt/realwm/lewm_pusht_slide',
  ['pusht_gen'], group='train')
J('pusht_ext_lewm', f'{P} {R}/extract.py --wm ckpt/realwm/lewm_pusht_slide --data data/realwm/pusht_slide.h5 '
  '--out feats/lewm_pusht_slide.tmp.npz && mv feats/lewm_pusht_slide.tmp.npz feats/lewm_pusht_slide.npz', ['pusht_train_lewm'])
J('pusht_probe_lewm', f'{P} {R}/controls.py --feats feats/lewm_pusht_slide.npz --seed 0', ['pusht_ext_lewm'],
  out=f'{O}/pusht/lewm_probe_s0.json')
J('pusht_tc_lewm', f'{P} {R}/theta_cond.py --wm ckpt/realwm/lewm_pusht_slide --feats feats/lewm_pusht_slide.npz --seed 0 '
  '--save-dir ckpt/realwm/tc_lewm_pusht_slide_s0', ['pusht_ext_lewm'], out=f'{O}/pusht/lewm_tc_s0.json')
J('pusht_use_lewm', f'{P} {R}/use_test.py --feats feats/lewm_pusht_slide.npz --wm ckpt/realwm/lewm_pusht_slide --seed 0',
  ['pusht_ext_lewm'], out=f'{O}/pusht/lewm_use_s0.json')

# 8. everything else from the omen plan: seeds 1, 2 of the expensive runs, the aux-loss weight sweep
for s in (1, 2):
    for m in ('pldm', 'lewm'):
        for t in T:
            plan(m, t, s, 'r11_plan', '--switch --variants frozen,probe_stale,probe,oracle')
for s in (1, 2):
    for t in T:
        R12('lewm', t, s, '', '--episodes 50')
        R12('pldm', t, s, '', '--episodes 50')
for s in (0, 1, 2):
    for m in ('pldm', 'lewm'):
        for t in T:
            for c, a in ([] if s == 0 else [('none', '--loss none')]) + [
                    (f'{l}_w{w}', f'--loss {l} --weight {w}') for l in ('persistence', 'utilisation')
                    for w in ((0.1, 10) if s == 0 else (0.1, 1, 10))]:
                J(f'r13_{m}_{t}_{c}_s{s}', f'{P} {R}/r13_aux.py {W(m, t)} {a} --seed {s} '
                  f'--save-dir ckpt/realwm/aux_{m}_{t}_{c}_s{s}', [f'ext_{m}_{t}'], out=f'{O}/r13_aux/{m}_{t}_{c}_s{s}.json')
for m in ('pldm', 'lewm'):
    for t in T:
        for c in ('persistence_w0.1', 'persistence_w10', 'utilisation_w0.1', 'utilisation_w10'):
            J(f'r13plan_{m}_{t}_{c}_s0', f'{P} {R}/wm_plan.py --task {t} {W(m, t)} --tc-dir ckpt/realwm/aux_{m}_{t}_{c}_s0 '
              f'--variants frozen,control --seed 0', [f'r13_{m}_{t}_{c}_s0'], out=f'{O}/r13_plan/{m}_{t}_{c}_s0.json')
for s in (1, 2):
    for t in T:
        J(f'r15_lewm_{t}_s{s}', f'{P} {R}/r15_active.py --task {t} {W("lewm", t)} --seed {s}', [f'ext_lewm_{t}'],
          out=f'{O}/r15_active/lewm_{t}_s{s}.json')
for s in (1, 2):
    for t in T:
        R12('lewm', t, s, '_ood', '--ood --theta-range 0.25,4 --episodes 50')
        R12('lewm', t, s, '_fric', '--unmodelled friction --episodes 50')
for s in (1, 2):
    for m in ('lewm', 'pldm'):
        for t in T:
            for h, r in ((20, 1), (20, 5), (20, 10), (20, 20), (10, 5), (10, 10)):
                J(f'replan_{m}_{t}_h{h}_r{r}_s{s}', f'{P} {R}/wm_plan.py --task {t} {W(m, t)} --tc-dir {tcdir(m, t, 0)} '
                  f'--seed {s} --horizon {h} --replan-every {r}', [f'ext_{m}_{t}', f'tc_{m}_{t}_s0'],
                  out=f'{O}/replan/{m}_{t}_h{h}_r{r}_s{s}.json')


# Priority (Dec 28 07:30 IST, 10 more pod hours): reorder the whole list by value; deps are by name,
# so order never breaks the DAG. Earlier pattern = earlier; unmatched last; stable within a group.
import re as _re
PRI = [
    r'^(gen|genood|genun|pusht_check|pusht_gen|train_|ext|extood|extun|vj_hf)',
    r'^tc_(lewm|pldm)_.*_s0$',
    r'^(ctrl|use|r10|r10big|r11|r11h10|r16|r16un|ctrlun|r9)_(lewm|pldm)_.*_s0$',
    r'^(pod3_wmplan|r11_plan|pod3_plan_ood|pod3_plan_ctx2)_.*_s0$',
    r'^r13_(lewm|pldm)_.*_(none|persistence_w1|utilisation_w1)_s0$',
    r'^r15_.*_s0$',
    r'^pusht_(train|ext|extood|gen_ood)',
    r'^tc_(lewm|pldm)_.*_s[12]$',
    r'^(ctrl|use|r10|r11|r16)_(lewm|pldm)_.*_s[12]$',
    r'^pusht_',
    r'^r12_(lewm|pldm)_(pendulum|cartpole|reacher)_s0_',
    r'^r13plan_.*_(none|persistence_w1|utilisation_w1)_s0$',
    r'^(pod3_wmplan|r11_plan)_.*_s[12]$',
    r'vjepa',
    r'^r12_.*_ol_s0_',
    r'^replan_.*_s0$',
    r'^r15_.*_s[12]$',
    r'^r12_lewm_.*_(ood|fric)_s0_',
    r'^r9_.*_s[12]$',
    r'^r13(plan)?_.*_s0$',
]


def _pri(j):
    for i, pat in enumerate(PRI):
        if _re.search(pat, j['name']):
            return i
    return len(PRI)


JOBS.sort(key=_pri)


# Two pods (Dec 28 07:45 IST): runs/logs/pod3/pod says A (this pod: seed 0, PushT, V-JEPA) or B (seeds 1, 2).
# B also keeps the shared inputs (data, features, LeWM/PLDM, seed-0 θ models), copied from A with their
# done markers, so its dependencies resolve.
import os as _os
_pf = 'runs/logs/pod3/pod'
POD = open(_pf).read().strip() if _os.path.exists(_pf) else 'ALL'  # fresh pod: everything
_shared = r'^(gen_|genood_|genun_|train_lewm|ext_(lewm|pldm)|extood_(lewm|pldm)|extun_(lewm|pldm)|tc_(lewm|pldm)_.*_s0$)'


def _is_b(n):
    return bool(_re.search(r'_s[12](_|$)', n)) and 'pusht' not in n and 'vjepa' not in n


if POD == 'A':
    JOBS = [j for j in JOBS if not _is_b(j['name'])]
elif POD == 'B':
    JOBS = [j for j in JOBS if _is_b(j['name']) or _re.search(_shared, j['name'])]
# POD == 'ALL': one pod runs everything (after the other pod is stopped)

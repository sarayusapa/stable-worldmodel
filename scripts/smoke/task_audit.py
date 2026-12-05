"""Which tasks are apt for *action-conditioned physics parameters*?

Solver-free audit of dm_control tasks (notes/task-choice.md). MuJoCo
itself is the "true equation": every transition is replayed from its exact
state with modified parameters. theta = per-body mass scales (inertia scaled
alike) and per-dof damping scales, sampled log-uniform in [0.5, 2] per
episode. Policy: smooth random (OU) actions.

Per task it reports:
  * theta effect per step: |s'(theta_true) - s'(nominal)|, relative to the
    per-dim std of the state CHANGE. Plus concentration: share of total
    theta "energy" in the top 10% of steps (PokeWorld: 0.96-0.99 -> theta
    matters only on rare steps; an apt task should be far lower).
  * coverage: fraction of steps where the effect is > 1% of state-change std.
  * action-conditioning: theta effect under the real action vs under zero
    action (ratio > 1 -> parameters show up through the response to actions).
  * identifiability: local Fisher information from finite-difference
    Jacobians d s'/d log theta_j (noise = 1% of state-change std), summed
    over windows of K = 8 / 32 transitions and the whole episode. Reports
    Cramer-Rao std of log theta_j (< 0.1 good, > 1 not identifiable), the
    condition number, and the weakest parameter combination.
  * contacts per step (MuJoCo ncon).

Run: python scripts/smoke/task_audit.py --out runs/task_audit.json
"""

import argparse
import json
import os
import time

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np  # noqa: E402
from dm_control import suite  # noqa: E402

TASKS = [
    ('pendulum', 'swingup'), ('cartpole', 'swingup'), ('acrobot', 'swingup'),
    ('reacher', 'easy'), ('point_mass', 'easy'), ('finger', 'spin'),
    ('ball_in_cup', 'catch'), ('hopper', 'hop'),
]


class Params:
    """Scale masses (+inertia) per body and damping per dof."""

    def __init__(self, physics, max_params, min_damping=0.05):
        m = physics.model
        self.m = m
        bodies = [b for b in range(1, m.nbody) if m.body_mass[b] > 1e-6]
        self.mass0 = m.body_mass.copy()
        self.inertia0 = m.body_inertia.copy()
        self.damp0 = np.maximum(m.dof_damping.copy(), min_damping)
        dofs = list(range(m.nv))
        self.names = ([f'mass:{m.id2name(b, "body")}' for b in bodies]
                      + [f'damping:dof{d}' for d in dofs])[:max_params]
        self.slots = ([('mass', b) for b in bodies]
                      + [('damp', d) for d in dofs])[:max_params]
        self.P = len(self.slots)
        self.set(np.zeros(self.P))

    def set(self, log_scale):
        m = self.m
        m.body_mass[:] = self.mass0
        m.body_inertia[:] = self.inertia0
        m.dof_damping[:] = self.damp0
        for (kind, i), ls in zip(self.slots, log_scale):
            s = float(np.exp(ls))
            if kind == 'mass':
                m.body_mass[i] = self.mass0[i] * s
                m.body_inertia[i] = self.inertia0[i] * s
            else:
                m.dof_damping[i] = self.damp0[i] * s


def replay(physics, n_sub, qpos, qvel, act, ctrl):
    d = physics.data
    d.qpos[:] = qpos
    d.qvel[:] = qvel
    if physics.model.na:
        d.act[:] = act
    d.ctrl[:] = ctrl
    for _ in range(n_sub):
        physics.step()
    return np.concatenate([d.qpos, d.qvel]).copy()


def audit_task(domain, task, episodes, length, max_params, seed, eps=0.02):
    env = suite.load(domain, task, task_kwargs={'random': seed})
    physics = env.physics
    n_sub = max(1, int(round(env.control_timestep() / physics.timestep())))
    spec = env.action_spec()
    prm = Params(physics, max_params)
    P = prm.P
    rng = np.random.default_rng(seed)
    rows = []  # per transition
    for ep in range(episodes):
        theta = rng.uniform(np.log(0.5), np.log(2.0), size=P)
        prm.set(theta)
        env.reset()
        a = np.zeros(spec.shape)
        for t in range(length):
            a = 0.8 * a + 0.2 * rng.uniform(spec.minimum, spec.maximum)
            a = np.clip(a, spec.minimum, spec.maximum)
            d = physics.data
            q, v = d.qpos.copy(), d.qvel.copy()
            act = d.act.copy() if physics.model.na else None
            s = np.concatenate([q, v])
            sn = replay(physics, n_sub, q, v, act, a)          # true theta
            ncon = int(physics.data.ncon)
            prm.set(np.zeros(P))
            sn_nom = replay(physics, n_sub, q, v, act, a)
            sn_nom0 = replay(physics, n_sub, q, v, act, np.zeros_like(a))
            prm.set(theta)
            sn0 = replay(physics, n_sub, q, v, act, np.zeros_like(a))
            J = np.zeros((len(s), P))
            for j in range(P):
                tp, tm = theta.copy(), theta.copy()
                tp[j] += eps
                tm[j] -= eps
                prm.set(tp)
                up = replay(physics, n_sub, q, v, act, a)
                prm.set(tm)
                dn = replay(physics, n_sub, q, v, act, a)
                J[:, j] = (up - dn) / (2 * eps)
            prm.set(theta)
            # leave the env in the true next state and continue
            physics.data.qpos[:] = sn[:len(q)]
            physics.data.qvel[:] = sn[len(q):]
            rows.append({'ep': ep, 's': s, 'sn': sn, 'eff': sn - sn_nom,
                         'eff0': sn0 - sn_nom0, 'J': J, 'ncon': ncon,
                         'a': a.copy()})
    prm.set(np.zeros(P))

    S = np.stack([r['s'] for r in rows])
    SN = np.stack([r['sn'] for r in rows])
    sig = (SN - S).std(0)
    sig = np.where(sig < 1e-8, 1.0, sig)
    E = np.stack([r['eff'] for r in rows]) / sig
    E0 = np.stack([r['eff0'] for r in rows]) / sig
    mag = np.sqrt((E ** 2).mean(1))
    mag0 = np.sqrt((E0 ** 2).mean(1))
    energy = mag ** 2
    k = max(1, len(energy) // 10)
    top = np.sort(energy)[::-1][:k].sum() / max(energy.sum(), 1e-30)
    A = np.stack([r['a'] for r in rows])
    amag = np.linalg.norm(A, axis=1)

    noise = 0.01
    Js = np.stack([r['J'] for r in rows]) / sig[None, :, None] / noise
    EP = np.array([r['ep'] for r in rows])

    def fisher_stats(K):
        crlb, conds, weak = [], [], []
        for e in range(episodes):
            idx = np.where(EP == e)[0]
            starts = range(0, len(idx) - K + 1, K) if K else [0]
            for st in starts:
                sel = idx[st:st + K] if K else idx
                F = np.einsum('tdi,tdj->ij', Js[sel], Js[sel])
                w, V = np.linalg.eigh(F)
                w = np.maximum(w, 1e-12)
                conds.append(float(w[-1] / w[0]))
                weak.append(np.abs(V[:, 0]))
                crlb.append(np.sqrt(np.diag(np.linalg.pinv(F))))
        if not crlb:
            return None
        crlb = np.median(np.stack(crlb), 0)
        return {
            'crlb_std_log_theta': {n: round(float(c), 4)
                                   for n, c in zip(prm.names, crlb)},
            'median_log10_condition': round(float(np.median(np.log10(conds))), 2),
            'weakest_direction': {n: round(float(c), 2) for n, c in
                                  zip(prm.names, np.mean(np.stack(weak), 0))},
        }

    cover = {}
    for j, n in enumerate(prm.names):
        g = np.sqrt((Js[:, :, j] * noise) ** 2).max(1)  # max dim |dS/dlog|
        cover[n] = round(float((g > 0.01).mean()), 3)

    return {
        'task': f'{domain}-{task}', 'params': prm.names, 'n_sub': n_sub,
        'state_dim': int(S.shape[1]), 'transitions': len(rows),
        'theta_effect_rms_rel_to_state_change': round(float(mag.mean()), 4),
        'theta_effect_median': round(float(np.median(mag)), 4),
        'coverage_effect_gt_1pct': round(float((mag > 0.01).mean()), 3),
        'top10pct_share_of_theta_energy': round(float(top), 3),
        'action_conditioning_ratio': round(float(mag.mean() / max(mag0.mean(), 1e-12)), 3),
        'corr_effect_vs_action_norm': round(float(np.corrcoef(mag, amag)[0, 1]), 3),
        'gradient_coverage_per_param': cover,
        'contacts_per_step': round(float(np.mean([r['ncon'] for r in rows])), 3),
        'frac_steps_with_contact': round(float(np.mean([r['ncon'] > 0 for r in rows])), 3),
        'fisher_K8': fisher_stats(8),
        'fisher_K32': fisher_stats(32),
        'fisher_episode': fisher_stats(0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=32)
    ap.add_argument('--length', type=int, default=200)
    ap.add_argument('--max-params', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tasks', default=','.join(f'{d}-{t}' for d, t in TASKS))
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = {}
    for name in args.tasks.split(','):
        domain, task = name.split('-', 1)
        t0 = time.time()
        try:
            r = audit_task(domain, task, args.episodes, args.length,
                           args.max_params, args.seed)
        except Exception as e:  # noqa: BLE001
            r = {'error': repr(e)}
        r['seconds'] = round(time.time() - t0, 1)
        out[name] = r
        print(json.dumps({name: r}), flush=True)
        with open(args.out, 'w') as f:
            json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()

"""Generate real dm_control episodes with per-episode physics (theta).

Uses the repo's swm/*DMControl-v0 wrappers (same rendering/camera as the
LeWM datasets, action_repeat 2). Per episode, masses (and damping) are
scaled log-uniformly in [0.5, 2] by editing the compiled MuJoCo model
directly -- the wrappers' density knobs are no-ops for the Pendulum and
CartPole poles (explicit mass= in the XML).

One stored row = one world-model step = FRAMESKIP wrapper steps. Columns
(HDF5, swm-loadable with frameskip=1):
  pixels  (224,224,3) uint8, gzip
  action  FRAMESKIP*A   the action block leaving this frame (0 on last row)
  state   solver state (see dmc_physics.py)
  theta   per-episode scales (repeated per row)
  limit   1 if the block leaving this frame touched a joint limit
Policy: smooth random (OU) actions per wrapper step; CartPole adds a weak
centring term so the cart stays clear of the rails.

Run: MUJOCO_GL=egl python scripts/realwm/gen_dmc.py --task reacher \
       --episodes 600 --steps 50 --out data/realwm/reacher.h5
"""

import argparse
import os
import sys
import time

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, os.path.dirname(__file__))

import gymnasium as gym  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402

import stable_worldmodel  # noqa: E402,F401  (registers swm envs)
from dmc_physics import ENV_IDS, SOLVERS  # noqa: E402

FRAMESKIP = 5
SCALE_RANGE = (0.5, 2.0)
FRICTION = {'pendulum': 0.1, 'cartpole': np.array([1.0, 0.0]),
            'reacher': 0.005}  # max dry friction per joint, ~10% of motor torque
KICK = {'pendulum': 4.0, 'cartpole': np.array([0.3, 4.0]),
        'reacher': 8.0}  # max initial |velocity| per joint (--kick)


def solver_state(task, qpos, qvel):
    if task == 'pendulum':
        return np.array([np.cos(qpos[0]), np.sin(qpos[0]), qvel[0]])
    if task == 'cartpole':
        return np.array([qpos[0], np.cos(qpos[1]), np.sin(qpos[1]),
                         qvel[0], qvel[1]])
    return np.array([np.cos(qpos[0]), np.sin(qpos[0]), np.cos(qpos[1]),
                     np.sin(qpos[1]), qvel[0], qvel[1]])


class PhysicsEditor:
    """Scale body masses/inertias and joint damping of a compiled model."""

    def __init__(self, task, model):
        self.task, self.m = task, model
        self.mass0 = model.body_mass.copy()
        self.inertia0 = model.body_inertia.copy()
        self.damp0 = model.dof_damping.copy()
        name = lambda b: model.id2name(b, 'body')  # noqa: E731
        self.bid = {name(b): b for b in range(model.nbody)}

    def set(self, theta):
        m = self.m
        m.body_mass[:] = self.mass0
        m.body_inertia[:] = self.inertia0
        m.dof_damping[:] = self.damp0
        groups = {
            'pendulum': [['pole'], None],
            'cartpole': [['cart'], ['pole_1']],
            'reacher': [['arm'], ['hand', 'finger']],
        }[self.task]
        for scale, bodies in zip(theta, groups):
            if bodies is None:
                continue
            for b in bodies:
                i = self.bid[b]
                m.body_mass[i] = self.mass0[i] * scale
                m.body_inertia[i] = self.inertia0[i] * scale
        if self.task in ('pendulum', 'reacher'):
            m.dof_damping[:] = self.damp0 * theta[-1]


def limit_hit(task, qpos):
    if task == 'reacher':
        return abs(qpos[1]) > 2.70
    if task == 'cartpole':
        return abs(qpos[0]) > 1.75
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True, choices=sorted(ENV_IDS))
    ap.add_argument('--episodes', type=int, default=600)
    ap.add_argument('--steps', type=int, default=50,
                    help='world-model steps per episode (rows = steps + 1)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--size', type=int, default=224)
    ap.add_argument('--out', required=True)
    ap.add_argument('--policy', default='random', choices=['random', 'passive'],
                    help='passive: zero actions (stress test: excitation)')
    ap.add_argument('--kick', action='store_true',
                    help='random initial velocities, so passive episodes move')
    ap.add_argument('--theta-ood', action='store_true',
                    help='each scale from [0.25, 0.5] or [2, 4] (outside training range)')
    ap.add_argument('--unmodelled', default=None, choices=['friction', 'lag', 'gear'],
                    help='add an effect the solver does not model: per-episode dry '
                         'joint friction, a one-step actuator delay, or a per-episode '
                         'motor strength (gear x0.7-1.4)')
    args = ap.parse_args()

    env = gym.make(ENV_IDS[args.task])
    w = env.unwrapped
    w.reset(seed=args.seed)
    editor = PhysicsEditor(args.task, w.env.physics.model)
    solver = SOLVERS[args.task]()
    K, A = solver.theta_dim, solver.action_dim
    rng = np.random.default_rng(args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t0 = time.time()
    with h5py.File(args.out, 'w') as f:
        T = args.steps + 1
        S = len(solver.state_names)
        cols = {
            'pixels': f.create_dataset(
                'pixels', (0, args.size, args.size, 3), np.uint8,
                maxshape=(None, args.size, args.size, 3),
                chunks=(1, args.size, args.size, 3), compression='gzip',
                compression_opts=4),
            'action': f.create_dataset('action', (0, FRAMESKIP * A), np.float32,
                                       maxshape=(None, FRAMESKIP * A)),
            'state': f.create_dataset('state', (0, S), np.float32,
                                      maxshape=(None, S)),
            'theta': f.create_dataset('theta', (0, K), np.float32,
                                      maxshape=(None, K)),
            'limit': f.create_dataset('limit', (0,), np.uint8,
                                      maxshape=(None,)),
        }
        ep_len, ep_off, ptr = [], [], 0
        gear0 = None
        for ep in range(args.episodes):
            theta = np.exp(rng.uniform(*np.log(SCALE_RANGE), size=K))
            if args.theta_ood:
                lo = rng.uniform(np.log(0.25), np.log(0.5), K)
                hi = rng.uniform(np.log(2.0), np.log(4.0), K)
                theta = np.exp(np.where(rng.random(K) < 0.5, lo, hi))
            w.reset(seed=int(rng.integers(1 << 30)))
            # the wrapper may recompile on reset; base values stay stock
            editor.m = w.env.physics.model
            editor.set(theta)
            ph = w.env.physics
            if args.unmodelled == 'friction':
                ph.model.dof_frictionloss[:] = rng.uniform(0, 1, ph.model.nv) * FRICTION[args.task]
            elif args.unmodelled == 'gear':
                if gear0 is None:  # stock value, captured before any edit
                    gear0 = ph.model.actuator_gear.copy()
                ph.model.actuator_gear[:] = gear0 * np.exp(rng.uniform(np.log(0.7), np.log(1.4)))
            a_prev = np.zeros(A)
            if args.kick:
                ph.data.qvel[:] = rng.uniform(-1, 1, ph.model.nv) * KICK[args.task]
            px = np.zeros((T, args.size, args.size, 3), np.uint8)
            act = np.zeros((T, FRAMESKIP * A), np.float32)
            st = np.zeros((T, S), np.float32)
            lim = np.zeros((T,), np.uint8)
            u = np.zeros(A)
            for t in range(T):
                px[t] = w.render(args.size, args.size)
                st[t] = solver_state(args.task, ph.data.qpos, ph.data.qvel)
                if t == T - 1:
                    break
                for k in range(FRAMESKIP):
                    u = np.clip(0.8 * u + 0.5 * rng.normal(size=A), -1, 1)
                    a = u.copy() if args.policy == 'random' else np.zeros(A)
                    if args.task == 'cartpole' and args.policy == 'random':
                        a[0] = np.clip(a[0] - 0.4 * ph.data.qpos[0]
                                       - 0.2 * ph.data.qvel[0], -1, 1)
                    act[t, k * A:(k + 1) * A] = a  # what was commanded
                    if args.unmodelled == 'lag':  # what the motor applies
                        a, a_prev = a_prev, a
                    w.step(a.astype(np.float32))
                    lim[t] |= limit_hit(args.task, ph.data.qpos)
            for name, arr in (('pixels', px), ('action', act), ('state', st),
                              ('theta', np.repeat(theta[None], T, 0)),
                              ('limit', lim)):
                ds = cols[name]
                ds.resize(ptr + T, axis=0)
                ds[ptr:ptr + T] = arr
            ep_len.append(T)
            ep_off.append(ptr)
            ptr += T
            if ep % 50 == 0:
                print(f'[gen] {args.task} ep {ep}/{args.episodes} '
                      f'{time.time() - t0:.0f}s', flush=True)
        f.create_dataset('ep_len', data=np.array(ep_len, np.int32))
        f.create_dataset('ep_offset', data=np.array(ep_off, np.int64))
        f.attrs['task'] = args.task
        f.attrs['frameskip'] = FRAMESKIP
        f.attrs['theta_names'] = ','.join(solver.theta_names)
    print(f'[gen] wrote {args.out} ({ptr} rows, '
          f'{os.path.getsize(args.out) / 1e9:.2f} GB, {time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()

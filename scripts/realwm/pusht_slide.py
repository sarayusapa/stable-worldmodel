"""R17 PushT-Slide: PushT where the block keeps sliding after a push, with per-episode floor drag.

Stock PushT is quasi-static (space damping 0: the block stops the moment contact ends, and with a
kinematic pusher its mass has no effect), so it has no physical parameter to infer. Here the block
gets a velocity function with linear and angular drag c_lin = 2 θ_lin /s, c_ang = 3 θ_ang /s
(θ log-uniform in [0.5, 2] per episode), so free slides follow dmc_physics.PushTSlideSolver exactly.

  check   exactness of the solver against pymunk on free-slide steps
  gen     data (HDF5 in gen_dmc.py's format: pixels, action, state, theta, limit = contact this step,
          ep_len, ep_offset, attrs task='pusht_slide'); scripted push-and-release policy

  python scripts/realwm/pusht_slide.py check
  python scripts/realwm/pusht_slide.py gen --episodes 1000 --out data/realwm/pusht_slide.h5
"""

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from dmc_physics import PushTSlideSolver  # noqa: E402

C0 = PushTSlideSolver.c0


def make_env(resolution=224):
    from stable_worldmodel.envs.pusht.env import PushT
    return PushT(resolution=resolution, relative=False, with_target=True)


def set_drag(env, theta):
    cl, ca = C0[0] * theta[0], C0[1] * theta[1]

    def vf(body, gravity, damping, dt):
        body.velocity = body.velocity * math.exp(-cl * dt)
        body.angular_velocity = body.angular_velocity * math.exp(-ca * dt)
    env.block.velocity_func = vf


def block_state(env):
    b = env.block  # centre of gravity (pymunk integrates it; b.position is the shape origin, offset for the T)
    p = b.local_to_world(b.center_of_gravity)
    return np.array([p[0], p[1], math.cos(b.angle), math.sin(b.angle),
                     b.velocity[0], b.velocity[1], b.angular_velocity], np.float32)


class Policy:
    """Approach a side of the block, strike through it, back off and let it slide."""

    def __init__(self, rng):
        self.rng, self.phase, self.k, self.plan = rng, 'approach', 0, None

    def __call__(self, env):
        rng = self.rng
        bp = np.array(env.block.position)
        ap = np.array(env.agent.position)
        if self.plan is None or self.k >= self.plan[1]:
            if self.phase == 'approach':
                ang = rng.uniform(0, 2 * np.pi)
                self.d = np.array([math.cos(ang), math.sin(ang)])
                self.target = bp - self.d * rng.uniform(80, 110)
                self.phase, self.plan, self.k = 'strike', ('approach', int(rng.integers(2, 5))), 0
            elif self.phase == 'strike':
                self.target = bp + self.d * rng.uniform(30, 130)
                self.phase, self.plan, self.k = 'release', ('strike', int(rng.integers(1, 3))), 0
            else:
                self.target = ap - self.d * rng.uniform(60, 120)
                self.phase, self.plan, self.k = 'approach', ('release', int(rng.integers(3, 9))), 0
        self.k += 1
        tgt = np.clip(self.target + rng.normal(0, 3, 2), 20, 492)
        return tgt.astype(np.float32)


def episode(env, theta, seed, steps, rng, size=224, render=True):
    env.reset(seed=seed)
    set_drag(env, theta)
    pol = Policy(rng)
    T = steps + 1
    px = np.zeros((T, size, size, 3), np.uint8) if render else None
    act = np.zeros((T, 2), np.float32)
    st = np.zeros((T, 7), np.float32)
    ag = np.zeros((T, 4), np.float32)
    lim = np.zeros((T,), np.uint8)
    for t in range(T):
        if render:
            px[t] = env.render()
        st[t] = block_state(env)
        ag[t] = np.r_[np.array(env.agent.position), np.array(env.agent.velocity)]
        if t == T - 1:
            break
        a = pol(env)
        act[t] = a
        _, _, _, _, info = env.step(a)
        lim[t] = env.n_contact_points > 0
    return px, act, st, ag, lim


def cmd_check(a):
    env = make_env()
    rng = np.random.default_rng(0)
    sol = PushTSlideSolver().double()
    errs, n_free = [], 0
    for ep in range(20):
        th = np.exp(rng.uniform(np.log(0.5), np.log(2.0), 2))
        _, act, st, _, lim = episode(env, th, int(rng.integers(1 << 30)), 50, rng, render=False)
        s = torch.tensor(st[:-1], dtype=torch.float64)
        pred = sol(s, torch.zeros(len(s), 2, dtype=torch.float64), torch.tensor(th)[None].expand(len(s), -1)).numpy()
        free = lim[:-1] == 0
        n_free += free.sum()
        moving = np.abs(st[:-1, 4:6]).max(1) > 1.0
        m = free & moving
        if m.any():
            scale = np.abs(st[1:] - st[:-1])[m].mean(0) + 1e-6
            errs.append((np.abs(pred[m] - st[1:][m]) / scale).max(1))
    e = np.concatenate(errs) if errs else np.zeros(1)
    print(f'[check] free steps {n_free}, moving free steps {len(e)}; |solver - pymunk| / mean |step change|: '
          f'median {np.median(e):.2e}, max {e.max():.2e}')


def cmd_gen(a):
    env = make_env(a.size)
    rng = np.random.default_rng(a.seed)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    t0 = time.time()
    with h5py.File(a.out, 'w') as f:
        f.attrs['task'] = 'pusht_slide'
        T = a.steps + 1
        cols = {
            'pixels': f.create_dataset('pixels', (0, a.size, a.size, 3), np.uint8, maxshape=(None, a.size, a.size, 3),
                                       chunks=(1, a.size, a.size, 3), compression='gzip', compression_opts=4),
            'action': f.create_dataset('action', (0, 2), np.float32, maxshape=(None, 2)),
            'state': f.create_dataset('state', (0, 7), np.float32, maxshape=(None, 7)),
            'agent': f.create_dataset('agent', (0, 4), np.float32, maxshape=(None, 4)),
            'theta': f.create_dataset('theta', (0, 2), np.float32, maxshape=(None, 2)),
            'limit': f.create_dataset('limit', (0,), np.uint8, maxshape=(None,)),
        }
        L, O, ptr = [], [], 0
        lo, hi = (0.25, 4.0) if a.theta_ood else (0.5, 2.0)
        for ep in range(a.episodes):
            th = np.exp(rng.uniform(np.log(lo), np.log(hi), 2))
            if a.theta_ood:  # outside the training box in at least one parameter
                j = rng.integers(0, 2)
                th[j] = np.exp(rng.uniform(np.log(0.25), np.log(0.5))) if rng.random() < 0.5 else \
                    np.exp(rng.uniform(np.log(2.0), np.log(4.0)))
            px, act, st, ag, lim = episode(env, th, int(rng.integers(1 << 30)), a.steps, rng, a.size)
            for name, arr in (('pixels', px), ('action', act), ('state', st), ('agent', ag),
                              ('theta', np.repeat(th[None].astype(np.float32), T, 0)), ('limit', lim)):
                cols[name].resize(ptr + T, axis=0)
                cols[name][ptr:ptr + T] = arr
            L.append(T)
            O.append(ptr)
            ptr += T
            if ep % 50 == 0:
                print(f'[gen] pusht_slide ep {ep}/{a.episodes} free-step share {1 - lim[:-1].mean():.2f} '
                      f'({time.time() - t0:.0f}s)', flush=True)
        f.create_dataset('ep_len', data=np.array(L, np.int32))
        f.create_dataset('ep_offset', data=np.array(O, np.int64))
    print(f'[gen] wrote {a.out}')


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('check')
    g = sp.add_parser('gen')
    g.add_argument('--episodes', type=int, default=1000)
    g.add_argument('--steps', type=int, default=50)
    g.add_argument('--size', type=int, default=224)
    g.add_argument('--seed', type=int, default=0)
    g.add_argument('--theta-ood', action='store_true')
    g.add_argument('--out', required=True)
    a = ap.parse_args()
    {'check': cmd_check, 'gen': cmd_gen}[a.cmd](a)


if __name__ == '__main__':
    main()

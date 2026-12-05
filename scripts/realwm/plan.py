"""Planning test (notes/claim-stress-test.md #26): does the probe's theta make a
model-based controller succeed more often than default theta?

Per test episode, in real MuJoCo (dm_control):
  1. sample theta (masses / damping, x0.5-2, as in training data), reset;
  2. context: 8 world-model steps of the data-generation random policy, filmed;
  3. theta from the context, four ways:
       default  theta = 1 (stock model)
       probe    frozen LeWM latents of the filmed context -> v3 paired probe
                (trained as in controls.py; never sees theta labels)
       fit      direct fit to the 8 MEASURED context transitions (needs true
                states at test time; the system-identification reference)
       true     the episode's real theta (ceiling)
  4. plan an action sequence through the differentiable solver to reach a
     random target at the end of the horizon, then execute it in MuJoCo:
       open     plan once, execute all of it (precision, no feedback)
       closed   replan every world-model step from the measured state (MPC)
  5. success = final state within tolerance of the target.
The planner itself sees the true current state in every variant; only theta
differs. A built-in check confirms that executing in MuJoCo matches the solver
under the true theta, so failures come from theta, not the plumbing.

Targets (end of a 10-step horizon):
  pendulum  pole at a random angle, nearly still   (|err| < 0.2 rad, |w| < 1)
  cartpole  cart at a random x in [-0.8, 0.8], slow (|err| < 0.1 m, |v| < 0.3)
  reacher   both joints at random angles, still    (|err| < 0.2 rad, |w| < 1)

Run: MUJOCO_GL=egl python scripts/realwm/plan.py --task pendulum \
        --out runs/realwm/plan/pendulum_s0.json
"""

import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, os.path.dirname(__file__))

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import wm_models  # noqa: E402
from controls import paired, train_probe  # noqa: E402
from dmc_physics import ENV_IDS, SOLVERS  # noqa: E402
from gen_dmc import FRAMESKIP, PhysicsEditor, solver_state  # noqa: E402
from principle import C, boot, fit_theta, r2, to_t, windows  # noqa: E402

TOL = {'pendulum': (0.2, 1.0), 'cartpole': (0.1, 0.3), 'reacher': (0.2, 1.0)}


def wrap(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


def final_errors(task, s, tgt):
    """(position error, speed) per episode; s, tgt are (N, S) numpy."""
    if task == 'pendulum':
        q, qt = np.arctan2(s[:, 1], s[:, 0]), np.arctan2(tgt[:, 1], tgt[:, 0])
        return np.abs(wrap(q - qt)), np.abs(s[:, 2])
    if task == 'cartpole':
        return np.abs(s[:, 0] - tgt[:, 0]), np.abs(s[:, 3])
    q = np.stack([np.arctan2(s[:, 1], s[:, 0]), np.arctan2(s[:, 3], s[:, 2])], 1)
    qt = np.stack([np.arctan2(tgt[:, 1], tgt[:, 0]), np.arctan2(tgt[:, 3], tgt[:, 2])], 1)
    return np.abs(wrap(q - qt)).max(1), np.abs(s[:, 4:6]).max(1)


def cost(task, s, tgt):
    """Differentiable final-state cost (N, S) -> (N,)."""
    if task == 'pendulum':
        return (2 * (1 - (s[:, 0] * tgt[:, 0] + s[:, 1] * tgt[:, 1]))) / 0.04 + s[:, 2] ** 2
    if task == 'cartpole':
        return (s[:, 0] - tgt[:, 0]) ** 2 / 0.01 + s[:, 3] ** 2 / 0.09
    return ((2 * (1 - (s[:, 0] * tgt[:, 0] + s[:, 1] * tgt[:, 1]))
             + 2 * (1 - (s[:, 2] * tgt[:, 2] + s[:, 3] * tgt[:, 3]))) / 0.04
            + (s[:, 4] ** 2 + s[:, 5] ** 2))


def limit_pen(task, s):
    """Keep plans away from joint limits the solver does not model
    (Reacher wrist +-160 deg, CartPole rails +-1.8 m)."""
    if task == 'reacher':
        return 100 * torch.relu(torch.atan2(s[:, 3], s[:, 2]).abs() - 2.4) ** 2
    if task == 'cartpole':
        return 100 * torch.relu(s[:, 0].abs() - 1.5) ** 2
    return torch.zeros_like(s[:, 0])


def sample_target(task, rng, n):
    if task == 'pendulum':
        a = rng.uniform(-math.pi, math.pi, n)
        return np.stack([np.cos(a), np.sin(a), np.zeros(n)], 1)
    if task == 'cartpole':
        x = rng.uniform(-0.8, 0.8, n)
        z = np.zeros(n)
        return np.stack([x, z + 1, z, z, z], 1)  # only x and xdot are scored
    a1, a2 = rng.uniform(-math.pi, math.pi, n), rng.uniform(-2.0, 2.0, n)
    z = np.zeros(n)
    return np.stack([np.cos(a1), np.sin(a1), np.cos(a2), np.sin(a2), z, z], 1)


def plan(solver, task, s0, theta, tgt, T, A, iters, restarts, init=None, lr=0.1):
    """Gradient-based shooting through the solver; best of `restarts` per
    episode. Returns actions (N, T, FRAMESKIP*A) in [-1, 1]."""
    N = len(s0)
    rep = lambda x: x.repeat_interleave(restarts, 0)  # noqa: E731
    s0r, thr, tgr = rep(s0), rep(theta), rep(tgt)
    raw = 0.5 * torch.randn(N * restarts, T, FRAMESKIP * A, device=s0.device)
    if init is not None:  # warm start: restart 0 of each episode
        raw.view(N, restarts, T, -1)[:, 0] = torch.atanh(init.clamp(-0.99, 0.99))
    raw.requires_grad_(True)
    opt = torch.optim.Adam([raw], lr=lr)
    for _ in range(iters):
        u = torch.tanh(raw)
        s, pen = s0r, 0
        for t in range(T):
            s = solver(s, u[:, t], thr)
            pen = pen + limit_pen(task, s)
        c = cost(task, s, tgr) + pen + 1e-3 * u.pow(2).mean((1, 2))
        opt.zero_grad()
        c.sum().backward()
        opt.step()
    with torch.no_grad():
        u = torch.tanh(raw)
        s = s0r
        for t in range(T):
            s = solver(s, u[:, t], thr)
        c = (cost(task, s, tgr) + limit_pen(task, s)).view(N, restarts)
        best = c.argmin(1)
        return u.view(N, restarts, T, -1)[torch.arange(N), best]


class Sim:
    """Direct MuJoCo stepping (no wrapper time limit), with per-episode theta
    and state restore. One wrapper step = set control + n_sub physics steps."""

    def __init__(self, task, seed):
        self.task = task
        self.env = gym.make(ENV_IDS[task])
        self.w = self.env.unwrapped
        self.w.reset(seed=seed)
        self.editor = PhysicsEditor(task, self.w.env.physics.model)
        self.n_sub = None

    @property
    def ph(self):
        return self.w.env.physics

    def reset(self, theta, seed):
        self.w.reset(seed=seed)
        self.editor.m = self.ph.model
        self.editor.set(theta)

    def state(self):
        return solver_state(self.task, self.ph.data.qpos, self.ph.data.qvel)

    def snapshot(self):
        return self.ph.data.qpos.copy(), self.ph.data.qvel.copy()

    def restore(self, theta, snap):
        self.editor.set(theta)
        self.ph.data.qpos[:], self.ph.data.qvel[:] = snap
        self.ph.forward()

    def wstep(self, a):
        self.ph.set_control(a)
        for _ in range(self.n_sub):
            self.ph.step()

    def calibrate(self, rng):
        """Find how many physics steps one wrapper step is, by matching w.step."""
        A = self.ph.model.nu
        snap, a = self.snapshot(), rng.uniform(-1, 1, A)
        self.w.step(a.astype(np.float32))
        ref = self.snapshot()
        for n in range(1, 6):
            self.ph.data.qpos[:], self.ph.data.qvel[:] = snap
            self.ph.forward()
            self.n_sub = n
            self.wstep(a)
            if np.allclose(self.ph.data.qpos, ref[0], atol=1e-8) and \
                    np.allclose(self.ph.data.qvel, ref[1], atol=1e-8):
                return n
        raise RuntimeError('direct stepping does not reproduce the wrapper step')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True, choices=sorted(ENV_IDS))
    ap.add_argument('--wm', default=None, help='default ckpt/realwm/lewm_<task>')
    ap.add_argument('--feats', default=None, help='default feats/lewm_<task>.npz')
    ap.add_argument('--out', required=True)
    ap.add_argument('--episodes', type=int, default=200)
    ap.add_argument('--horizon', type=int, default=10)
    ap.add_argument('--iters', type=int, default=300)
    ap.add_argument('--restarts', type=int, default=8)
    ap.add_argument('--probe-steps', type=int, default=3000)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    task, T = args.task, args.horizon
    wm_path = args.wm or f'ckpt/realwm/lewm_{task}'
    feats = args.feats or f'feats/lewm_{task}.npz'
    dev = torch.device('cuda')
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(1000 + args.seed)
    solver = SOLVERS[task]().to(dev)
    K, A = solver.theta_dim, solver.action_dim
    names = list(solver.theta_names)

    # ---- probe, trained exactly as in controls.py (paired, 8 context steps)
    F = dict(np.load(feats, allow_pickle=True))
    Tr = to_t(windows(F, F['train'], stride=4), dev)
    scale = (Tr['sn'] - Tr['s']).reshape(-1, Tr['s'].shape[-1]).std(0).clamp_min(1e-6)
    x = paired(Tr).float()
    mu, sd = x.reshape(-1, x.shape[-1]).mean(0), x.reshape(-1, x.shape[-1]).std(0) + 1e-5
    probe = train_probe(solver, (x - mu) / sd, Tr, scale, args.probe_steps, args.seed,
                        solver.raw_for(solver.theta_nominal))
    del Tr, x, F
    wm = wm_models.load(wm_path).to(dev).eval()
    meta = json.load(open(os.path.join(wm_path, 'meta.json')))
    a_mean, a_std = np.array(meta['action_mean']), np.array(meta['action_std'])
    print(f'[plan] {task}: probe trained ({time.time() - t0:.0f}s)', flush=True)

    # ---- context episodes in real MuJoCo
    sim = Sim(task, args.seed)
    n_sub = sim.calibrate(rng)
    N = args.episodes
    thetas = np.exp(rng.uniform(np.log(0.5), np.log(2.0), (N, K)))
    seeds = rng.integers(1 << 30, size=N)
    px = np.zeros((N, C + 1, 224, 224, 3), np.uint8)
    st = np.zeros((N, C + 1, len(solver.state_names)), np.float32)
    act = np.zeros((N, C + 1, FRAMESKIP * A), np.float32)
    snaps = []
    for e in range(N):
        sim.reset(thetas[e], int(seeds[e]))
        u = np.zeros(A)
        for t in range(C + 1):
            px[e, t] = sim.w.render(224, 224)
            st[e, t] = sim.state()
            if t == C:
                break
            for k in range(FRAMESKIP):  # the data-generation policy
                u = np.clip(0.8 * u + 0.5 * rng.normal(size=A), -1, 1)
                a = u.copy()
                if task == 'cartpole':
                    a[0] = np.clip(a[0] - 0.4 * sim.ph.data.qpos[0] - 0.2 * sim.ph.data.qvel[0], -1, 1)
                sim.wstep(a)
                act[e, t, k * A:(k + 1) * A] = a
        snaps.append(sim.snapshot())
    print(f'[plan] {N} context episodes filmed ({time.time() - t0:.0f}s, n_sub={n_sub})', flush=True)

    # ---- theta from the context, four ways
    th = {'default': torch.ones(N, K, device=dev),
          'true': torch.tensor(thetas, dtype=torch.float32, device=dev)}
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        Z, ZH = [], []
        an = torch.tensor((act - a_mean) / a_std, dtype=torch.float32)
        for i in range(0, N, 16):
            z = wm.encode(torch.from_numpy(px[i:i + 16]).to(dev))
            zh = wm.predict_next(z, an[i:i + 16].to(dev))
            Z.append(wm.pool(z).float().half().float())
            ZH.append(wm.pool(zh).float().half().float())
    z, zh = torch.cat(Z), torch.cat(ZH)
    a_t = torch.tensor(act, device=dev)
    feat = paired({'z': z[:, :C], 'zn': z[:, 1:C + 1], 'zh': zh[:, :C], 'a': a_t[:, :C]})
    with torch.no_grad():
        th['probe'] = solver.bound(probe((feat - mu) / sd))
    s_t = torch.tensor(st, device=dev)
    th['fit'] = fit_theta(solver, s_t[:, :C], a_t[:, :C], s_t[:, 1:C + 1],
                          torch.ones(N, C, device=dev), scale,
                          solver.raw_for(th['default']).clone(), 400)
    lt = np.log(thetas)
    out = {'task': task, 'wm': wm_path, 'feats': feats, 'seed': args.seed, 'episodes': N,
           'horizon': T, 'tolerance': TOL[task], 'theta_names': names, 'n_sub': n_sub,
           'theta_r2': {k: dict(zip(names, r2(np.log(th[k].cpu().numpy()), lt)))
                        for k in ('probe', 'fit')}}

    # ---- targets, planning, execution
    tgt = torch.tensor(sample_target(task, rng, N), dtype=torch.float32, device=dev)
    s_start = s_t[:, C]

    def execute(e, theta_true, snap, blocks):
        sim.restore(theta_true, snap)
        for blk in blocks:
            for k in range(FRAMESKIP):
                sim.wstep(blk[k * A:(k + 1) * A])
        return sim.state(), sim.snapshot()

    def score(final):
        pe, ve = final_errors(task, final, tgt.cpu().numpy())
        ok = (pe < TOL[task][0]) & (ve < TOL[task][1])
        return ok, pe

    res, okmap = {}, {}
    # check: under the TRUE theta, the solver's prediction of an open-loop plan
    # equals what MuJoCo does (so plan quality differences come from theta)
    for name in ('true', 'default', 'probe', 'fit'):
        U = plan(solver, task, s_start, th[name], tgt, T, A, args.iters, args.restarts)
        Un = U.detach().cpu().numpy()
        fin = np.stack([execute(e, thetas[e], snaps[e], Un[e])[0] for e in range(N)])
        ok_o, pe_o = score(fin)
        if name == 'true':
            with torch.no_grad():
                s = s_start
                for t in range(T):
                    s = solver(s, U[:, t], th['true'])
            gap = np.abs(s.cpu().numpy() - fin).max(1)
            out['check_solver_vs_mujoco'] = {'max': float(gap.max()), 'median': float(np.median(gap)),
                                             'frac_above_1e-3': float((gap > 1e-3).mean())}
        # closed loop: replan every step from the measured state (warm start)
        cur = s_start.clone()
        cs = [snaps[e] for e in range(N)]
        prev = U
        for k in range(T):
            Uk = plan(solver, task, cur, th[name], tgt, T - k, A, args.iters // 3,
                      args.restarts, init=prev)
            Ukn = Uk.detach().cpu().numpy()
            nxt = []
            for e in range(N):
                s_e, cs[e] = execute(e, thetas[e], cs[e], Ukn[e, :1])
                nxt.append(s_e)
            cur = torch.tensor(np.stack(nxt), dtype=torch.float32, device=dev)
            prev = Uk[:, 1:]
        ok_c, pe_c = score(cur.cpu().numpy())
        res[name] = {'open': {'success': float(ok_o.mean()), 'pos_err_median': float(np.median(pe_o))},
                     'closed': {'success': float(ok_c.mean()), 'pos_err_median': float(np.median(pe_c))}}
        okmap[name] = (ok_o.astype(float), ok_c.astype(float))
        print(f"[plan] {task} {name:8s} open {ok_o.mean():.2f} (err {np.median(pe_o):.3f}) | "
              f"closed {ok_c.mean():.2f} (err {np.median(pe_c):.3f}) ({time.time() - t0:.0f}s)", flush=True)
    for a, b in (('probe', 'default'), ('true', 'probe'), ('fit', 'probe')):
        res[f'{a}_minus_{b}'] = {m: boot(okmap[a][i] - okmap[b][i]) for i, m in enumerate(('open', 'closed'))}
    out['results'] = res
    out['seconds'] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, 'w'), indent=1)
    print(f"[done] {args.out} (solver vs MuJoCo under true theta: {out['check_solver_vs_mujoco']})")


if __name__ == '__main__':
    main()

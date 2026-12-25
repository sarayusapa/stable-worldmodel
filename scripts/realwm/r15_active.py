"""R15: active identification. Choose the probing motion that makes θ easiest to read.

Before the task, the system is driven for C = 8 steps with one of:
  random    the data-generation policy (smooth random actions; what the probe was trained on)
  zero      no actions (passive)
  designed  actions that maximise the Fisher information of log θ (D-optimal: log det of the
            same Fisher matrix as principle.py's Cramér-Rao bound, one-step predictions, computed
            at the default θ since the true θ is unknown), found by gradient ascent through the
            solver from the episode's start state
These 8 steps are filmed and encoded; θ is read (a) by the label-free probe from the latents and
(b) by direct fitting to the true states (reference). Then the task: reach a random target,
planning through the solver with the θ read by the probe (closed loop, as plan.py). Metrics:
probe θ error, fit θ error, Cramér-Rao bound of the probing trajectory, task success.

  python scripts/realwm/r15_active.py --task cartpole --out runs/realwm/r15_active/cartpole_s0.json
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import wm_models  # noqa: E402
from controls import paired, train_probe  # noqa: E402
from dmc_physics import SOLVERS  # noqa: E402
from gen_dmc import FRAMESKIP  # noqa: E402
from plan import TOL, Sim, final_errors, limit_pen, plan, sample_target  # noqa: E402
from principle import C, boot, fit_theta, r2, to_t, windows  # noqa: E402

H = wm_models.HISTORY


def fisher(solver, s_traj, u, lt, scale, eps=0.02, noise=0.01):
    """One-step Fisher information of log θ along a trajectory. s_traj (N,C,S) states before each
    step, u (N,C,act), lt (N,K) log θ -> (N,K,K)."""
    J = []
    for j in range(lt.shape[1]):
        up, dn = lt.clone(), lt.clone()
        up[:, j] += eps
        dn[:, j] -= eps
        f = lambda t: solver(s_traj, u, t.exp()[:, None].expand(-1, s_traj.shape[1], -1))  # noqa: E731
        J.append((f(up) - f(dn)) / (2 * eps) / scale / noise)
    J = torch.stack(J, -1).flatten(1, 2)
    return J.transpose(1, 2) @ J + 1e-6 * torch.eye(lt.shape[1], device=lt.device)


def design(solver, task, s0, scale, iters=200, restarts=4):
    """D-optimal probing actions from s0 (N,S) at the default θ."""
    N, K = len(s0), solver.theta_dim
    A = solver.action_dim * FRAMESKIP
    rep = lambda x: x.repeat_interleave(restarts, 0)  # noqa: E731
    raw = 0.8 * torch.randn(N * restarts, C, A, device=s0.device)
    raw.requires_grad_(True)
    opt = torch.optim.Adam([raw], lr=0.1)
    lt0 = torch.zeros(N * restarts, K, device=s0.device)
    s0r = rep(s0)
    th0 = lt0.exp()

    def traj(u):
        s, ss, pen = s0r, [], 0
        for t in range(C):
            ss.append(s)
            s = solver(s, u[:, t], th0)
            pen = pen + limit_pen(task, s)
        return torch.stack(ss, 1), pen
    for _ in range(iters):
        u = torch.tanh(raw)
        ss, pen = traj(u)
        obj = torch.logdet(fisher(solver, ss, u, lt0, scale)) - pen
        opt.zero_grad()
        (-obj).sum().backward()
        opt.step()
    with torch.no_grad():
        u = torch.tanh(raw)
        ss, pen = traj(u)
        obj = (torch.logdet(fisher(solver, ss, u, lt0, scale)) - pen).view(N, restarts)
        return u.view(N, restarts, C, -1)[torch.arange(N), obj.argmax(1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True, choices=['pendulum', 'cartpole', 'reacher'])
    ap.add_argument('--wm', default=None)
    ap.add_argument('--feats', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--episodes', type=int, default=100)
    ap.add_argument('--horizon', type=int, default=10)
    ap.add_argument('--iters', type=int, default=300)
    ap.add_argument('--restarts', type=int, default=8)
    ap.add_argument('--probe-steps', type=int, default=3000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    task = a.task
    wm_path = a.wm or f'ckpt/realwm/lewm_{task}'
    feats = a.feats or f'feats/lewm_{task}.npz'
    dev = torch.device('cuda')
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(5000 + a.seed)
    solver = SOLVERS[task]().to(dev)
    K, A = solver.theta_dim, solver.action_dim
    names = list(solver.theta_names)
    F = dict(np.load(feats, allow_pickle=True))
    Tr = to_t(windows(F, F['train'], stride=4), dev)
    scale = (Tr['sn'] - Tr['s']).reshape(-1, Tr['s'].shape[-1]).std(0).clamp_min(1e-6)
    x = paired(Tr).float()
    mu, sd = x.reshape(-1, x.shape[-1]).mean(0), x.reshape(-1, x.shape[-1]).std(0) + 1e-5
    probe = train_probe(solver, (x - mu) / sd, Tr, scale, a.probe_steps, a.seed, solver.raw_for(solver.theta_nominal))
    del Tr, x, F
    wm = wm_models.load(wm_path).to(dev).eval()
    meta = json.load(open(os.path.join(wm_path, 'meta.json')))
    a_mean, a_std = np.array(meta['action_mean']), np.array(meta['action_std'])

    sim = Sim(task, a.seed)
    sim.calibrate(rng)
    N = a.episodes
    thetas = np.exp(rng.uniform(np.log(0.5), np.log(2.0), (N, K)))
    seeds = rng.integers(1 << 30, size=N)
    tgt = torch.tensor(sample_target(task, rng, N), dtype=torch.float32, device=dev)
    starts = []
    for e in range(N):
        sim.reset(thetas[e], int(seeds[e]))
        starts.append((sim.snapshot(), sim.state()))
    s_start = torch.tensor(np.stack([s for _, s in starts]), dtype=torch.float32, device=dev)
    U_des = design(solver, task, s_start, scale).cpu().numpy()
    print(f'[r15] {task}: probe ready, designed actions ({time.time() - t0:.0f}s)', flush=True)

    out = {'task': task, 'seed': a.seed, 'episodes': N, 'theta_names': names, 'results': {}}
    okmap = {}
    lt_true = np.log(thetas)
    for mode in ('random', 'zero', 'designed'):
        px = np.zeros((N, C + 1, 224, 224, 3), np.uint8)
        st = np.zeros((N, C + 1, len(solver.state_names)), np.float32)
        act = np.zeros((N, C + 1, FRAMESKIP * A), np.float32)
        snaps = []
        for e in range(N):
            sim.restore(thetas[e], starts[e][0])
            u = np.zeros(A)
            for t in range(C + 1):
                px[e, t] = sim.w.render(224, 224)
                st[e, t] = sim.state()
                if t == C:
                    break
                for k in range(FRAMESKIP):
                    if mode == 'random':
                        u = np.clip(0.8 * u + 0.5 * rng.normal(size=A), -1, 1)
                        ac = u.copy()
                        if task == 'cartpole':
                            ac[0] = np.clip(ac[0] - 0.4 * sim.ph.data.qpos[0] - 0.2 * sim.ph.data.qvel[0], -1, 1)
                    elif mode == 'zero':
                        ac = np.zeros(A)
                    else:
                        ac = U_des[e, t, k * A:(k + 1) * A]
                    sim.wstep(ac)
                    act[e, t, k * A:(k + 1) * A] = ac
            snaps.append(sim.snapshot())
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            Zs, ZHs = [], []
            an = torch.tensor((act - a_mean) / a_std, dtype=torch.float32)
            for i in range(0, N, 16):
                z = wm.encode(torch.from_numpy(px[i:i + 16]).to(dev))
                Zs.append(z.float().half().float())
                ZHs.append(wm.predict_next(z, an[i:i + 16].to(dev)).float().half().float())
        z, zh = torch.cat(Zs), torch.cat(ZHs)
        a_t = torch.tensor(act, device=dev)
        with torch.no_grad():
            th_p = solver.bound(probe((paired({'z': z[:, :C], 'zn': z[:, 1:C + 1], 'zh': zh[:, :C],
                                               'a': a_t[:, :C]}) - mu) / sd))
        s_t = torch.tensor(st, device=dev)
        th_f = fit_theta(solver, s_t[:, :C], a_t[:, :C], s_t[:, 1:C + 1], torch.ones(N, C, device=dev), scale,
                         solver.raw_for(torch.ones(N, K, device=dev)).clone(), 400)
        with torch.no_grad():
            Fi = fisher(solver, s_t[:, :C], a_t[:, :C], torch.tensor(lt_true, dtype=torch.float32, device=dev), scale)
            crlb = torch.linalg.inv(Fi).diagonal(dim1=1, dim2=2).sqrt().median(0).values.cpu().numpy()
        # task: plan through the solver with the probe's θ, closed loop from the end of probing
        cur = s_t[:, C].clone()
        cs = list(snaps)
        prev = None
        for k in range(a.horizon):
            Uk = plan(solver, task, cur, th_p, tgt, a.horizon - k, A,
                      a.iters if k == 0 else a.iters // 3, a.restarts, init=prev)
            Ukn = Uk.detach().cpu().numpy()
            nxt = []
            for e in range(N):
                sim.restore(thetas[e], cs[e])
                for j in range(FRAMESKIP):
                    sim.wstep(Ukn[e, 0, j * A:(j + 1) * A])
                cs[e] = sim.snapshot()
                nxt.append(sim.state())
            cur = torch.tensor(np.stack(nxt), dtype=torch.float32, device=dev)
            prev = Uk[:, 1:]
        pe, ve = final_errors(task, cur.cpu().numpy(), tgt.cpu().numpy())
        ok = (pe < TOL[task][0]) & (ve < TOL[task][1])
        okmap[mode] = ok.astype(float)
        lp, lf = np.log(th_p.cpu().numpy()), np.log(th_f.cpu().numpy())
        out['results'][mode] = {
            'probe_r2': dict(zip(names, r2(lp, lt_true))),
            'probe_abs_log_err_median': float(np.median(np.abs(lp - lt_true))),
            'fit_r2': dict(zip(names, r2(lf, lt_true))),
            'fit_abs_log_err_median': float(np.median(np.abs(lf - lt_true))),
            'crlb_std_log_theta': dict(zip(names, map(float, crlb))),
            'action_rms': float(np.sqrt((act[:, :C] ** 2).mean())),
            'task_success': float(ok.mean())}
        print(f"[r15] {task} {mode:8s} probe |log err| {out['results'][mode]['probe_abs_log_err_median']:.3f} "
              f"fit {out['results'][mode]['fit_abs_log_err_median']:.3f} crlb {crlb} success {ok.mean():.2f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    for x_, y_ in (('designed', 'random'), ('designed', 'zero'), ('random', 'zero')):
        out['results'][f'{x_}_minus_{y_}_success'] = boot(okmap[x_] - okmap[y_])
    out['seconds'] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    print(f'[done] {a.out}')


if __name__ == '__main__':
    main()

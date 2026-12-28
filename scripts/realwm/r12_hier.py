"""R12: long-horizon planning with a hierarchy. World model = high level, θ + solver = low level.

Task: reach a far goal in Ttot = M x K steps (default 3 x 10), executed in real MuJoCo. Success =
final state within plan.py's tolerances. Each segment of K steps:
  high level proposes the next waypoint (full state) and re-plans after every segment:
    wm      CEM over the remaining horizon through the frozen world model + decoder (from the
            filmed, encoded frames); waypoint = decoded imagined state K steps ahead
    oracle  gradient planning over the remaining horizon through the solver with TRUE θ from the
            true state; waypoint = solver state K steps ahead (feasible by construction)
    line    straight line in state space from the current state to the goal (no world model)
    none    no waypoints: the goal itself is the target of every segment (flat, long horizon)
  low level drives the system to the waypoint in K steps: gradient MPC through the solver with
    θ = default | probe (label-free, from the filmed context) | true, re-planned every step from
    the measured state. Final segment uses the task cost.
Per-level diagnostics (same episodes, targets and θ for every variant; saved per episode):
  seg_err        reached-state error vs the waypoint it was given (low level)
  feasible       could the TRUE-θ executor reach that waypoint from the same state? (a shadow run on
                 a restored snapshot; if not, the high level proposed an infeasible waypoint)
  imag_gap       wm only: decoded imagined waypoint vs what MuJoCo does under the same actions
  dec_err        wm only: decoder state error of the current frames at each re-plan
  probe_theta    probe θ relative error (perception)
Failure labels are assigned afterwards from these logs (summarize step): perception | infeasible
waypoint | θ error | solver mismatch | bad plan.

  python scripts/realwm/r12_hier.py --task cartpole --out runs/realwm/r12_hier/cartpole_s0.json
"""

import argparse
import json
import math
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
from plan import TOL, Sim, cost, final_errors, limit_pen, plan  # noqa: E402
from principle import C, boot, r2, to_t, windows  # noqa: E402
from wm_plan import train_decoder  # noqa: E402

H = wm_models.HISTORY


def far_targets(task, rng, n):
    if task == 'cartpole':  # far along the track: needs several segments
        x = rng.choice([-1, 1], n) * rng.uniform(0.8, 1.4, n)
        z = np.zeros(n)
        return np.stack([x, z + 1, z, z, z], 1)
    if task == 'pendulum':  # near upright: needs pumping energy under the torque limit
        a = math.pi + rng.uniform(-0.6, 0.6, n)
        return np.stack([np.cos(a), np.sin(a), np.zeros(n)], 1)
    a1, a2 = rng.uniform(-math.pi, math.pi, n), rng.uniform(-2.0, 2.0, n)
    z = np.zeros(n)
    return np.stack([np.cos(a1), np.sin(a1), np.cos(a2), np.sin(a2), z, z], 1)


def renorm(task, s):
    """Project a state onto valid (cos, sin) pairs."""
    s = s.clone()
    pairs = {'pendulum': [(0, 1)], 'cartpole': [(1, 2)], 'reacher': [(0, 1), (2, 3)]}[task]
    for i, j in pairs:
        n = torch.sqrt(s[:, i] ** 2 + s[:, j] ** 2).clamp_min(1e-6)
        s[:, i], s[:, j] = s[:, i] / n, s[:, j] / n
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True, choices=['pendulum', 'cartpole', 'reacher'])
    ap.add_argument('--wm', default=None)
    ap.add_argument('--feats', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--episodes', type=int, default=100)
    ap.add_argument('--segments', type=int, default=3)
    ap.add_argument('--seg-len', type=int, default=10)
    ap.add_argument('--high', default='wm,oracle,line,none')
    ap.add_argument('--low', default='default,probe,true')
    ap.add_argument('--iters', type=int, default=300, help='gradient planner iterations (first plan)')
    ap.add_argument('--restarts', type=int, default=8)
    ap.add_argument('--samples', type=int, default=256)
    ap.add_argument('--elites', type=int, default=25)
    ap.add_argument('--cem-iters', type=int, default=6)
    ap.add_argument('--probe-steps', type=int, default=3000)
    ap.add_argument('--dec-steps', type=int, default=8000)
    ap.add_argument('--theta-range', default='0.5,2')
    ap.add_argument('--ood', action='store_true')
    ap.add_argument('--unmodelled', default=None, choices=['friction'],
                    help='per-episode dry joint friction in MuJoCo that the solver does not model')
    ap.add_argument('--exec-every', type=int, default=1, help='low level re-plans every R steps (R = seg-len: open loop per segment)')
    ap.add_argument('--tol-scale', type=float, default=1.0, help='multiply the success tolerances')
    ap.add_argument('--no-shadow', action='store_true', help='skip the feasibility shadow runs')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    task, M, K = a.task, a.segments, a.seg_len
    TOLS = (TOL[task][0] * a.tol_scale, TOL[task][1] * a.tol_scale)
    Ttot = M * K
    wm_path = a.wm or f'ckpt/realwm/lewm_{task}'
    feats = a.feats or f'feats/lewm_{task}.npz'
    dev = torch.device('cuda')
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(4000 + a.seed)
    solver = SOLVERS[task]().to(dev)
    Kth, A = solver.theta_dim, solver.action_dim
    names = list(solver.theta_names)

    F = dict(np.load(feats, allow_pickle=True))
    Tr = to_t(windows(F, F['train'], stride=4), dev)
    scale = (Tr['sn'] - Tr['s']).reshape(-1, Tr['s'].shape[-1]).std(0).clamp_min(1e-6)
    s_sd = torch.tensor(np.asarray(F['state'][F['train']], np.float32).reshape(-1, F['state'].shape[-1]).std(0) + 1e-3,
                        device=dev)
    x = paired(Tr).float()
    mu, sd = x.reshape(-1, x.shape[-1]).mean(0), x.reshape(-1, x.shape[-1]).std(0) + 1e-5
    probe = train_probe(solver, (x - mu) / sd, Tr, scale, a.probe_steps, a.seed, solver.raw_for(solver.theta_nominal))
    del Tr, x
    decode = train_decoder(F, dev, a.dec_steps)
    del F
    wm = wm_models.load(wm_path).to(dev).eval()
    for p in wm.parameters():
        p.requires_grad_(False)
    meta = json.load(open(os.path.join(wm_path, 'meta.json')))
    a_mean = torch.tensor(meta['action_mean'], dtype=torch.float32, device=dev)
    a_std = torch.tensor(meta['action_std'], dtype=torch.float32, device=dev)

    def enc(px):
        out = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for i in range(0, len(px), 16):
                out.append(wm.encode(torch.from_numpy(np.ascontiguousarray(px[i:i + 16])).to(dev)).float().half().float())
        return torch.cat(out)

    # ---- context episodes
    sim = Sim(task, a.seed)
    sim.calibrate(rng)
    N = a.episodes
    lo, hi = (float(v) for v in a.theta_range.split(','))
    thetas = np.exp(rng.uniform(np.log(lo), np.log(hi), (N, Kth)))
    if a.ood:
        j = rng.integers(0, Kth, N)
        side = rng.random(N) < 0.5
        thetas[np.arange(N), j] = np.where(side, np.exp(rng.uniform(np.log(0.25), np.log(0.5), N)),
                                           np.exp(rng.uniform(np.log(2.0), np.log(4.0), N)))
    fric = rng.uniform(0, 1, (N, sim.ph.model.nv)) * {'pendulum': 0.1, 'cartpole': 1.0, 'reacher': 0.005}[task] \
        if a.unmodelled == 'friction' else None
    seeds = rng.integers(1 << 30, size=N)

    def set_episode_physics(e):
        sim.editor.set(thetas[e])
        if fric is not None:
            sim.ph.model.dof_frictionloss[:] = fric[e]

    px = np.zeros((N, C + 1, 224, 224, 3), np.uint8)
    act = np.zeros((N, C + 1, FRAMESKIP * A), np.float32)
    snaps, s0 = [], []
    for e in range(N):
        sim.reset(thetas[e], int(seeds[e]))
        set_episode_physics(e)
        u = np.zeros(A)
        for t in range(C + 1):
            px[e, t] = sim.w.render(224, 224)
            if t == C:
                break
            for k in range(FRAMESKIP):
                u = np.clip(0.8 * u + 0.5 * rng.normal(size=A), -1, 1)
                ac = u.copy()
                if task == 'cartpole':
                    ac[0] = np.clip(ac[0] - 0.4 * sim.ph.data.qpos[0] - 0.2 * sim.ph.data.qvel[0], -1, 1)
                sim.wstep(ac)
                act[e, t, k * A:(k + 1) * A] = ac
        snaps.append(sim.snapshot())
        s0.append(sim.state())
    z_ctx = enc(px)
    del px
    a_ctx = torch.tensor(act, device=dev)
    with torch.no_grad():
        zh = torch.cat([wm.predict_next(z_ctx[i:i + 64], (a_ctx[i:i + 64] - a_mean) / a_std) for i in range(0, N, 64)])
        feat = paired({'z': z_ctx[:, :C], 'zn': z_ctx[:, 1:C + 1], 'zh': zh[:, :C], 'a': a_ctx[:, :C]})
        th_probe = solver.bound(probe((feat - mu) / sd))
    TH = {'default': torch.ones(N, Kth, device=dev), 'probe': th_probe,
          'true': torch.tensor(thetas, dtype=torch.float32, device=dev)}
    goal = torch.tensor(far_targets(task, rng, N), dtype=torch.float32, device=dev)
    print(f'[r12] {task}: ready, probe θ R² {r2(np.log(th_probe.cpu().numpy()), np.log(thetas))} '
          f'({time.time() - t0:.0f}s)', flush=True)

    # ---- helpers
    def exec_steps(e, snap, blocks, render=False):
        sim.restore(thetas[e], snap)
        if fric is not None:
            sim.ph.model.dof_frictionloss[:] = fric[e]
        frames = []
        for blk in blocks:
            for k in range(FRAMESKIP):
                sim.wstep(blk[k * A:(k + 1) * A])
            if render:
                frames.append(sim.w.render(224, 224))
        return sim.state(), sim.snapshot(), frames

    def wp_cost(s, wp, final):
        if final:
            return cost(task, s, wp) + limit_pen(task, s)
        return (((s - wp) / s_sd) ** 2).sum(-1) + limit_pen(task, s)

    def low_plan(s_cur, th, wp, Tk, final, iters, init=None):
        """Gradient MPC through the solver toward wp (as plan.plan, with a waypoint cost)."""
        n = len(s_cur)
        R = a.restarts
        rep = lambda x_: x_.repeat_interleave(R, 0)  # noqa: E731
        s0r, thr, wpr = rep(s_cur), rep(th), rep(wp)
        raw = 0.5 * torch.randn(n * R, Tk, FRAMESKIP * A, device=dev)
        if init is not None:
            raw.view(n, R, Tk, -1)[:, 0] = torch.atanh(init.clamp(-0.99, 0.99))
        raw.requires_grad_(True)
        opt = torch.optim.Adam([raw], lr=0.1)
        for _ in range(iters):
            uu = torch.tanh(raw)
            s = s0r
            for t in range(Tk):
                s = solver(s, uu[:, t], thr)
            c = wp_cost(s, wpr, final) + 1e-3 * uu.pow(2).mean((1, 2))
            opt.zero_grad()
            c.sum().backward()
            opt.step()
        with torch.no_grad():
            uu = torch.tanh(raw)
            s = s0r
            for t in range(Tk):
                s = solver(s, uu[:, t], thr)
            best = wp_cost(s, wpr, final).view(n, R).argmin(1)
            return uu.view(n, R, Tk, -1)[torch.arange(n), best]

    def run_segment(s_cur, snaps_cur, th, wp, final, render, Th=None):
        """Closed-loop low level for K steps, planning Th (default K) steps ahead; returns states,
        snapshots, last H frames per episode."""
        Th = Th or K
        prev = None
        frames = [[] for _ in range(N)]
        j = 0
        for k in range(K):
            if k % a.exec_every == 0:  # re-plan from the measured state (every step by default)
                U = low_plan(s_cur, th, wp, Th - k, final, a.iters if k == 0 else a.iters // 3, init=prev)
                Un = U.detach().cpu().numpy()
                j = 0
            nxt = []
            for e in range(N):
                st_e, snaps_cur[e], fr = exec_steps(e, snaps_cur[e], Un[e, j:j + 1], render=render)
                nxt.append(st_e)
                if render:
                    frames[e] = (frames[e] + fr)[-H:]
                    hist_a[e] = (hist_a[e] + [Un[e, j]])[-(H - 1):]
            s_cur = torch.tensor(np.stack(nxt), dtype=torch.float32, device=dev)
            j += 1
            prev = U[:, j:] if U.shape[1] > j else None
        return s_cur, snaps_cur, frames

    def seg_err(s, wp, final):
        pe, ve = final_errors(task, s.cpu().numpy(), wp.cpu().numpy())
        return pe

    # high levels
    def high_wm(zhist, ahist, Trem):
        """CEM through the frozen world model over the remaining horizon; returns (waypoint, actions)."""
        B, D = N, FRAMESKIP * A
        m = torch.zeros(B, Trem, D, device=dev)
        sdv = torch.full((B, Trem, D), 0.6, device=dev)
        with torch.no_grad():
            for _ in range(a.cem_iters):
                U = (m[:, None] + sdv[:, None] * torch.randn(B, a.samples, Trem, D, device=dev)).clamp(-1, 1)
                U[:, 0] = m.clamp(-1, 1)
                cs = []
                for i in range(0, B, 16):
                    zs = list(zhist[i:i + 16].repeat_interleave(a.samples, 0).unbind(1))
                    acts = list(ahist[i:i + 16].repeat_interleave(a.samples, 0).unbind(1))
                    uu = U[i:i + 16].reshape(-1, Trem, D)
                    pen = 0
                    for t in range(Trem):
                        acts.append(uu[:, t])
                        nxt = wm._step(torch.stack(zs[-H:], 1), (torch.stack(acts[-H:], 1) - a_mean) / a_std)
                        s = decode(zs[-1], nxt, uu[:, t])
                        pen = pen + limit_pen(task, s)
                        zs.append(nxt)
                    cs.append((cost(task, s, goal[i:i + 16].repeat_interleave(a.samples, 0)) + pen).view(-1, a.samples))
                c = torch.cat(cs)
                el = U[torch.arange(B)[:, None], c.topk(min(a.elites, a.samples), 1, largest=False).indices]
                m, sdv = el.mean(1), el.std(1).clamp_min(0.05)
            # waypoint: decoded imagined state after K steps (or the goal on the last segment)
            zs, acts = list(zhist.unbind(1)), list(ahist.unbind(1))
            for t in range(min(K, Trem)):
                acts.append(m[:, t])
                nxt = wm._step(torch.stack(zs[-H:], 1), (torch.stack(acts[-H:], 1) - a_mean) / a_std)
                s = decode(zs[-1], nxt, m[:, t])
                zs.append(nxt)
        return renorm(task, s), m

    def high_oracle(s_cur, Trem):
        U = plan(solver, task, s_cur, TH['true'], goal, Trem, A, a.iters, a.restarts)
        with torch.no_grad():
            s = s_cur
            for t in range(min(K, Trem)):
                s = solver(s, U[:, t], TH['true'])
        return s

    def high_line(s_cur, Trem):
        f = min(K, Trem) / Trem
        return renorm(task, s_cur + f * (goal - s_cur))

    # ---- run every (high, low) pair on the same episodes
    out = {'task': task, 'wm': wm_path, 'seed': a.seed, 'episodes': N, 'segments': M, 'seg_len': K,
           'tolerance': TOLS, 'theta_names': names, 'ood': a.ood, 'unmodelled': a.unmodelled,
           'probe_theta_r2': dict(zip(names, r2(np.log(th_probe.cpu().numpy()), np.log(thetas)))),
           'probe_theta_rel_err': (th_probe.cpu().numpy() / thetas - 1).tolist(),
           'results': {}, 'per_episode': {}}
    okmap = {}
    for hl in a.high.split(','):
        for ll in a.low.split(','):
            s_cur = torch.tensor(np.stack(s0), dtype=torch.float32, device=dev)
            snaps_cur = list(snaps)
            zhist, ahist = z_ctx[:, C - H + 1:C + 1], a_ctx[:, C - H + 1:C]
            hist_a = [list(ahist[e].cpu().numpy()) for e in range(N)]
            log = {'seg_err': [], 'feasible': [], 'imag_gap': [], 'dec_err': []}
            for sgi in range(M):
                Trem = Ttot - sgi * K
                final = sgi == M - 1
                if hl == 'wm':
                    with torch.no_grad():
                        sd_now = decode(zhist[:, -2], zhist[:, -1], ahist[:, -1])
                    log['dec_err'].append(seg_err(renorm(task, sd_now), s_cur, False).tolist())
                    wp, Uh = high_wm(zhist, ahist, Trem)
                    # imagination gap: what MuJoCo does under the high level's own K actions
                    Un = Uh[:, :K].cpu().numpy()
                    real = np.stack([exec_steps(e, snaps_cur[e], Un[e])[0] for e in range(N)])
                    log['imag_gap'].append(final_errors(task, real, wp.cpu().numpy())[0].tolist())
                elif hl == 'oracle':
                    wp = high_oracle(s_cur, Trem)
                elif hl == 'line':
                    wp = high_line(s_cur, Trem)
                else:
                    wp = goal
                if final or hl == 'none':
                    wp = goal if final else wp
                seg_final = final or hl == 'none'
                if not a.no_shadow and not seg_final and ll != 'true':  # can the true-θ executor reach wp?
                    sh_s, _, _ = run_segment(s_cur, list(snaps_cur), TH['true'], wp, False, render=False)
                    log['feasible'].append((seg_err(sh_s, wp, False) < TOLS[0]).tolist())
                s_new, snaps_cur, frames = run_segment(s_cur, snaps_cur, TH[ll], wp, seg_final, render=(hl == 'wm'),
                                                       Th=Trem if hl == 'none' else K)
                if not seg_final:
                    log['seg_err'].append(seg_err(s_new, wp, False).tolist())
                s_cur = s_new
                if hl == 'wm' and not final:
                    zhist = enc(np.stack([np.stack(fr) for fr in frames]))
                    ahist = torch.tensor(np.stack([np.stack(h) for h in hist_a]), dtype=torch.float32, device=dev)
            pe, ve = final_errors(task, s_cur.cpu().numpy(), goal.cpu().numpy())
            ok = (pe < TOLS[0]) & (ve < TOLS[1])
            name = f'{hl}+{ll}'
            okmap[name] = ok.astype(float)
            seg_ok = np.asarray(log['seg_err']) < TOLS[0] if log['seg_err'] else np.zeros((0, N))
            out['results'][name] = {
                'success': float(ok.mean()), 'pos_err_median': float(np.median(pe)),
                'seg_reached': float(seg_ok.mean()) if seg_ok.size else None,
                'feasible': float(np.mean(log['feasible'])) if log['feasible'] else None,
                'imag_gap_median': float(np.median(log['imag_gap'])) if log['imag_gap'] else None,
                'dec_err_median': float(np.median(log['dec_err'])) if log['dec_err'] else None}
            out['per_episode'][name] = {'success': ok.tolist(), 'final_pos_err': pe.tolist(), **log}
            print(f"[r12] {task} {name:14s} success {ok.mean():.2f} seg {out['results'][name]['seg_reached']} "
                  f"feasible {out['results'][name]['feasible']} ({time.time() - t0:.0f}s)", flush=True)
    for x_, y_ in (('wm+probe', 'wm+default'), ('wm+true', 'wm+probe'), ('oracle+probe', 'oracle+default'),
                   ('wm+probe', 'none+probe'), ('wm+probe', 'line+probe'), ('none+probe', 'none+default')):
        if x_ in okmap and y_ in okmap:
            out['results'][f'{x_}_minus_{y_}'] = boot(okmap[x_] - okmap[y_])
    out['seconds'] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, 'w'))
    print(f'[done] {a.out}')


if __name__ == '__main__':
    main()

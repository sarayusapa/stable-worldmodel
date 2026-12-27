"""Planning THROUGH the world model: does giving the predictor θ make it plan better?

E10 (plan.py) planned through the physics solver. Here the planner only has the
world model: the predictor rolls latents forward, a decoder (trained on the
training episodes, as in fan.py) turns the last latents into a state, and CEM
searches actions that put that state on the target. Execution and scoring are
in real MuJoCo, same targets and tolerances as plan.py. Predictors:
  frozen   the original world model (ignores θ, E3)
  control  fine-tuned without θ (theta_cond.py control.pt: same extra training)
  probe    θ-conditioned, θ from our label-free probe on the filmed context
           (theta_cond.py probe.pt): the deployable, label-free fix
  oracle   θ-conditioned, given the true θ (oracle.pt): the ceiling
Open loop (plan once) and closed loop (re-plan every step from a newly filmed
and encoded frame). Needs theta_cond.py --save-dir for the task.

  python scripts/realwm/wm_plan.py --task cartpole --tc-dir ckpt/realwm/tc_lewm_cartpole \
      --out runs/realwm/wmplan/cartpole_s0.json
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
from plan import TOL, Sim, cost, final_errors, limit_pen, sample_target  # noqa: E402
from principle import C, Decoder, boot, r2, to_t, windows  # noqa: E402
from theta_cond import ThetaWM  # noqa: E402

H = wm_models.HISTORY


def train_decoder(F, dev, steps):
    """s_{t+1} = dec(z_t, z_{t+1}, a_t) on training episodes; differentiable."""
    tr = np.asarray(F['train'])
    z = torch.tensor(np.asarray(F['z'][tr], np.float32), device=dev)
    a = torch.tensor(np.asarray(F['action'][tr], np.float32), device=dev)
    s = torch.tensor(np.asarray(F['state'][tr], np.float32), device=dev)
    z0, z1, a0, s1 = (x.reshape(-1, x.shape[-1]) for x in (z[:, :-1], z[:, 1:], a[:, :-1], s[:, 1:]))
    zm, zs = z0.mean(0), z0.std(0) + 1e-5
    am, asd = a0.mean(0), a0.std(0) + 1e-5
    sm, ssd = s1.mean(0), s1.std(0) + 1e-6
    dec = Decoder(2 * z0.shape[1] + a0.shape[1], s1.shape[1]).to(dev)
    opt = torch.optim.AdamW(dec.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    y = (s1 - sm) / ssd

    def inp(za, zb, aa):
        return torch.cat([(za - zm) / zs, (zb - zm) / zs, (aa - am) / asd], -1)
    for _ in range(steps):
        i = torch.randint(0, len(z0), (1024,), device=dev)
        loss = (dec(inp(z0[i], z1[i], a0[i])) - y[i]).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    dec.eval()
    for p in dec.parameters():
        p.requires_grad_(False)
    return lambda za, zb, aa: dec(inp(za, zb, aa)) * ssd + sm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True, choices=['pendulum', 'cartpole', 'reacher'])
    ap.add_argument('--wm', default=None)
    ap.add_argument('--feats', default=None)
    ap.add_argument('--tc-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--episodes', type=int, default=100)
    ap.add_argument('--horizon', type=int, default=10)
    ap.add_argument('--samples', type=int, default=256)
    ap.add_argument('--elites', type=int, default=25)
    ap.add_argument('--iters', type=int, default=6)
    ap.add_argument('--probe-steps', type=int, default=3000)
    ap.add_argument('--dec-steps', type=int, default=8000)
    ap.add_argument('--variants', default='frozen,control,probe,oracle')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ctx', type=int, default=C, help='context steps the probe reads (last ctx of C)')
    ap.add_argument('--theta-range', default='0.5,2', help='θ multipliers sampled log-uniform in lo,hi')
    ap.add_argument('--ood', action='store_true',
                    help='force one parameter per episode outside the training range 0.5-2')
    ap.add_argument('--replan-every', type=int, default=1,
                    help='closed loop: execute this many steps of each plan before re-planning')
    ap.add_argument('--switch', action='store_true',
                    help='R11: film C steps at theta1, then one parameter jumps (x0.5 or x2) and C more '
                         'steps are filmed before planning; probe_stale keeps the theta read before '
                         'the jump, probe re-reads it from the last C steps, oracle gets the new theta')
    args = ap.parse_args()
    t0 = time.time()
    task, T = args.task, args.horizon
    wm_path = args.wm or f'ckpt/realwm/lewm_{task}'
    feats = args.feats or f'feats/lewm_{task}.npz'
    dev = torch.device('cuda')
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(2000 + args.seed)
    solver = SOLVERS[task]().to(dev)
    K, A = solver.theta_dim, solver.action_dim
    names = list(solver.theta_names)

    # ---- probe (as plan.py) and decoder, from the training episodes
    F = dict(np.load(feats, allow_pickle=True))
    Tr = to_t(windows(F, F['train'], stride=4), dev)
    scale = (Tr['sn'] - Tr['s']).reshape(-1, Tr['s'].shape[-1]).std(0).clamp_min(1e-6)
    cs = slice(C - args.ctx, C)
    x = paired(Tr, cs).float()
    mu, sd = x.reshape(-1, x.shape[-1]).mean(0), x.reshape(-1, x.shape[-1]).std(0) + 1e-5
    probe = train_probe(solver, (x - mu) / sd, Tr, scale, args.probe_steps, args.seed,
                        solver.raw_for(solver.theta_nominal), cs=cs)
    del Tr, x
    decode = train_decoder(F, dev, args.dec_steps)
    del F
    wm = wm_models.load(wm_path).to(dev).eval()
    for p in wm.parameters():
        p.requires_grad_(False)
    meta = json.load(open(os.path.join(wm_path, 'meta.json')))
    a_mean = torch.tensor(meta['action_mean'], dtype=torch.float32, device=dev)
    a_std = torch.tensor(meta['action_std'], dtype=torch.float32, device=dev)
    models = {}
    for v in ('control', 'probe', 'oracle'):
        if not os.path.exists(os.path.join(args.tc_dir, f'{v}.pt')):  # e.g. r13_aux.py dirs: control only
            continue
        ck = torch.load(os.path.join(args.tc_dir, f'{v}.pt'), map_location='cpu', weights_only=False)
        m = ThetaWM(wm, K).to(dev)
        m.load_state_dict(ck['state_dict'])
        models[v] = m.eval()
        c_mu, c_sd = ck['mu'].to(dev), ck['sd'].to(dev)
    print(f'[wmplan] {task}: probe, decoder, models ready ({time.time() - t0:.0f}s)', flush=True)

    def enc(px):  # uint8 (N, t, H, W, 3) -> latents (N, t, D), rounded like the cached feats
        out = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for i in range(0, len(px), 16):
                out.append(wm.encode(torch.from_numpy(np.ascontiguousarray(px[i:i + 16])).to(dev))
                           .float().half().float())
        return torch.cat(out)

    # ---- context episodes in real MuJoCo (as plan.py)
    sim = Sim(task, args.seed)
    sim.calibrate(rng)
    N = args.episodes
    lo, hi = (float(v) for v in args.theta_range.split(','))
    thetas = np.exp(rng.uniform(np.log(lo), np.log(hi), (N, K)))
    if args.ood:  # one parameter per episode in the outer bands [lo, 0.5) or (2, hi]
        j = rng.integers(0, K, N)
        side = rng.random(N) < 0.5
        out_v = np.where(side, np.exp(rng.uniform(np.log(lo), np.log(0.5), N)),
                         np.exp(rng.uniform(np.log(2.0), np.log(hi), N)))
        thetas[np.arange(N), j] = out_v
    seeds = rng.integers(1 << 30, size=N)
    thetas1 = thetas.copy()
    if args.switch:  # one parameter jumps between the two filmed windows
        j = rng.integers(0, K, N)
        mult = np.where(rng.random(N) < 0.5, 0.5, 2.0)
        thetas = thetas1.copy()
        thetas[np.arange(N), j] = np.clip(thetas1[np.arange(N), j] * mult, 0.25, 4.0)
    NC = 2 * C if args.switch else C  # filmed context steps
    px = np.zeros((N, NC + 1, 224, 224, 3), np.uint8)
    act = np.zeros((N, NC + 1, FRAMESKIP * A), np.float32)
    snaps = []
    for e in range(N):
        sim.reset(thetas1[e], int(seeds[e]))
        u = np.zeros(A)
        for t in range(NC + 1):
            if args.switch and t == C:
                sim.editor.set(thetas[e])
            px[e, t] = sim.w.render(224, 224)
            if t == NC:
                break
            for k in range(FRAMESKIP):
                u = np.clip(0.8 * u + 0.5 * rng.normal(size=A), -1, 1)
                a = u.copy()
                if task == 'cartpole':
                    a[0] = np.clip(a[0] - 0.4 * sim.ph.data.qpos[0] - 0.2 * sim.ph.data.qvel[0], -1, 1)
                sim.wstep(a)
                act[e, t, k * A:(k + 1) * A] = a
        snaps.append(sim.snapshot())
    z_ctx = enc(px)
    del px
    a_ctx = torch.tensor(act, device=dev)
    with torch.no_grad():
        zh = torch.cat([wm.predict_next(z_ctx[i:i + 64], ((a_ctx[i:i + 64] - a_mean) / a_std))
                        for i in range(0, N, 64)])
        def read(w0):  # probe theta from the filmed window w0 .. w0+C
            f_ = paired({'z': z_ctx[:, w0:w0 + C], 'zn': z_ctx[:, w0 + 1:w0 + C + 1],
                         'zh': zh[:, w0:w0 + C], 'a': a_ctx[:, w0:w0 + C]}, cs)
            return solver.bound(probe((f_ - mu) / sd))
        th_probe = read(NC - C)
        th_stale = read(0)
    th_true = torch.tensor(thetas, dtype=torch.float32, device=dev)
    lt = {'probe': (torch.log(th_probe) - c_mu) / c_sd, 'oracle': (torch.log(th_true) - c_mu) / c_sd,
          'probe_stale': (torch.log(th_stale) - c_mu) / c_sd}
    print(f'[wmplan] context filmed, probe θ R² {r2(np.log(th_probe.cpu().numpy()), np.log(thetas))} '
          f'({time.time() - t0:.0f}s)', flush=True)

    def step_fn(v):
        if v == 'frozen':
            return lambda zh_, ah_, l_: wm._step(zh_, ah_)
        m = models['probe' if v == 'probe_stale' else v]
        return lambda zh_, ah_, l_: m.step(zh_, ah_, None if v == 'control' else l_)

    def plan_cost(v, zhist, ahist, U, l, tgt):
        """zhist (B,H,D) real latents, ahist (B,H-1,act) raw past actions, U (B,S,Tk,act) raw."""
        B, S, Tk, _ = U.shape
        rep = lambda x: x.repeat_interleave(S, 0)  # noqa: E731
        zs = list(rep(zhist).unbind(1))
        acts = list(rep(ahist).unbind(1))
        u = U.reshape(B * S, Tk, -1)
        li = rep(l) if l is not None else None
        f = step_fn(v)
        pen = 0
        for t in range(Tk):
            acts.append(u[:, t])
            ah = (torch.stack(acts[-H:], 1) - a_mean) / a_std
            nxt = f(torch.stack(zs[-H:], 1), ah, li)
            s = decode(zs[-1], nxt, u[:, t])
            pen = pen + limit_pen(task, s)
            zs.append(nxt)
        c = cost(task, s, rep(tgt)) + pen + 1e-3 * u.pow(2).mean((1, 2))
        return c.view(B, S)

    def cem(v, zhist, ahist, l, tgt, Tk, init=None):
        B, D = len(zhist), FRAMESKIP * A
        m = torch.zeros(B, Tk, D, device=dev) if init is None else init.clone()
        s = torch.full((B, Tk, D), 0.6, device=dev)
        S = args.samples
        with torch.no_grad():
            for _ in range(args.iters):
                U = (m[:, None] + s[:, None] * torch.randn(B, S, Tk, D, device=dev)).clamp(-1, 1)
                U[:, 0] = m.clamp(-1, 1)  # keep the current mean as a candidate
                c = torch.cat([plan_cost(v, zhist[i:i + 32], ahist[i:i + 32], U[i:i + 32],
                                         None if l is None else l[i:i + 32], tgt[i:i + 32])
                               for i in range(0, B, 32)])
                el = U[torch.arange(B)[:, None], c.topk(min(args.elites, S), 1, largest=False).indices]
                m, s = el.mean(1), el.std(1).clamp_min(0.05)
        return m

    def execute(theta_true, snap, blocks, render=False):
        sim.restore(theta_true, snap)
        for blk in blocks:
            for k in range(FRAMESKIP):
                sim.wstep(blk[k * A:(k + 1) * A])
        frame = sim.w.render(224, 224) if render else None
        return sim.state(), sim.snapshot(), frame

    tgt = torch.tensor(sample_target(task, rng, N), dtype=torch.float32, device=dev)

    def score(final):
        pe, ve = final_errors(task, final, tgt.cpu().numpy())
        return (pe < TOL[task][0]) & (ve < TOL[task][1]), pe

    out = {'task': task, 'wm': wm_path, 'tc_dir': args.tc_dir, 'seed': args.seed, 'episodes': N,
           'horizon': T, 'tolerance': TOL[task], 'theta_names': names, 'ctx': args.ctx,
           'theta_range': [lo, hi], 'ood': args.ood, 'replan_every': args.replan_every,
           'switch': args.switch,
           'cem': {'samples': args.samples, 'elites': args.elites, 'iters': args.iters},
           'probe_theta_r2': dict(zip(names, r2(np.log(th_probe.cpu().numpy()), np.log(thetas))))}
    if args.switch:
        out['probe_stale_theta_r2'] = dict(zip(names, r2(np.log(th_stale.cpu().numpy()), np.log(thetas))))
        out['probe_rel_err_after_switch'] = float(np.median(np.abs(th_probe.cpu().numpy() / thetas - 1)))
        out['stale_rel_err_after_switch'] = float(np.median(np.abs(th_stale.cpu().numpy() / thetas - 1)))
    res, okmap = {}, {}
    for v in args.variants.split(','):
        l = lt.get(v)
        zhist0, ahist0 = z_ctx[:, NC - H + 1:NC + 1], a_ctx[:, NC - H + 1:NC]
        Uo = cem(v, zhist0, ahist0, l, tgt, T)
        Un = Uo.cpu().numpy()
        fin = np.stack([execute(thetas[e], snaps[e], Un[e])[0] for e in range(N)])
        ok_o, pe_o = score(fin)
        # closed loop: execute one step, film + encode the new frame, re-plan
        zhist, ahist = zhist0.clone(), ahist0.clone()
        cs, prev = list(snaps), Uo
        R = max(1, args.replan_every)
        for k in range(0, T, R):
            Uk = cem(v, zhist, ahist, l, tgt, T - k, init=prev)
            Ukn = Uk.cpu().numpy()
            for j in range(min(R, T - k)):  # execute R steps of this plan, filming each frame
                nxt, frames = [], []
                for e in range(N):
                    s_e, cs[e], fr = execute(thetas[e], cs[e], Ukn[e, j:j + 1], render=True)
                    nxt.append(s_e)
                    frames.append(fr)
                znew = enc(np.stack(frames)[:, None])[:, 0]
                zhist = torch.cat([zhist[:, 1:], znew[:, None]], 1)
                ahist = torch.cat([ahist[:, 1:], Uk[:, j:j + 1]], 1)
            prev = Uk[:, R:] if R < T - k else None
        ok_c, pe_c = score(np.stack(nxt))
        res[v] = {'open': {'success': float(ok_o.mean()), 'pos_err_median': float(np.median(pe_o))},
                  'closed': {'success': float(ok_c.mean()), 'pos_err_median': float(np.median(pe_c))}}
        okmap[v] = (ok_o.astype(float), ok_c.astype(float))
        print(f"[wmplan] {task} {v:8s} open {ok_o.mean():.2f} (err {np.median(pe_o):.3f}) | closed "
              f"{ok_c.mean():.2f} (err {np.median(pe_c):.3f}) ({time.time() - t0:.0f}s)", flush=True)
    for a, b in (('probe', 'frozen'), ('probe', 'control'), ('oracle', 'probe'), ('control', 'frozen'),
                 ('probe', 'probe_stale'), ('probe_stale', 'frozen')):
        if a in okmap and b in okmap:
            res[f'{a}_minus_{b}'] = {m: boot(okmap[a][i] - okmap[b][i]) for i, m in enumerate(('open', 'closed'))}
    out['results'] = res
    out['seconds'] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, 'w'), indent=1)
    print(f'[done] {args.out}')


if __name__ == '__main__':
    main()

"""R10: counterfactual imagination, quantified ("what if this pole were twice as heavy?").

For held-out episodes, from a start state at t0, the recorded actions are re-simulated in MuJoCo
with the episode's own θ and with one parameter changed (x0.5, x2). The world model rolls out from
the same 3 start frames:
  frozen   the original model (cannot be told θ)
  oracle   θ-conditioned model given the changed true θ
  probe    θ-conditioned model (probe variant) given the probe's reading of this episode with the
           same change applied (label-free counterfactual: read θ, then imagine x m)
Latents -> states with the decoder of fan.py. Metrics, per variant, over the horizon:
  cf_err      normalised state error vs MuJoCo at the changed θ
  effect      predicted change (changed - own θ rollout) vs true change: ratio of norms and cosine
  sign_acc    share of state dims where the predicted change has the true sign (|true| > small)

  python scripts/realwm/r10_cf.py --task cartpole --data data/realwm/cartpole.h5 \
      --wm ckpt/realwm/lewm_cartpole --feats feats/lewm_cartpole.npz \
      --tc-dir ckpt/realwm/tc_lewm_cartpole --out runs/realwm/r10_cf/lewm_cartpole_s0.json
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, os.path.dirname(__file__))

import gymnasium as gym  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import stable_worldmodel  # noqa: E402,F401
import wm_models  # noqa: E402
from counterfactual import qpos_qvel  # noqa: E402
from dmc_physics import ENV_IDS, SOLVERS  # noqa: E402
from fan import train_decoder  # noqa: E402
from gen_dmc import FRAMESKIP, PhysicsEditor, solver_state  # noqa: E402
from theta_cond import ThetaWM  # noqa: E402

H = wm_models.HISTORY


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True, choices=sorted(ENV_IDS))
    ap.add_argument('--data', required=True)
    ap.add_argument('--wm', required=True)
    ap.add_argument('--feats', required=True)
    ap.add_argument('--tc-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-eps', type=int, default=60)
    ap.add_argument('--t0', type=int, default=10)
    ap.add_argument('--horizon', type=int, default=15)
    ap.add_argument('--mults', default='0.5,2')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device('cuda')
    task = a.task
    names = list(SOLVERS[task].theta_names)
    K = len(names)
    F = dict(np.load(a.feats, allow_pickle=True))
    decode = train_decoder(F, dev)
    s_sd = np.asarray(F['state'][F['train']], np.float32).reshape(-1, F['state'].shape[-1]).std(0) + 1e-6
    wm = wm_models.load(a.wm).to(dev).eval()
    meta = json.load(open(os.path.join(a.wm, 'meta.json')))
    a_mu, a_sd = np.array(meta['action_mean'], np.float32), np.array(meta['action_std'], np.float32)
    models, lth_probe = {}, None
    for v in ('probe', 'oracle'):
        ck = torch.load(os.path.join(a.tc_dir, f'{v}.pt'), map_location='cpu', weights_only=False)
        m = ThetaWM(wm, K).to(dev)
        m.load_state_dict(ck['state_dict'])
        models[v] = m.eval()
        c_mu, c_sd = ck['mu'].to(dev), ck['sd'].to(dev)
        if v == 'probe':
            lth_probe = np.asarray(ck['lth_probe'])
    with h5py.File(a.data) as f:
        O = f['ep_offset'][:]
        state, action, theta_all = f['state'][:], f['action'][:], f['theta'][:]
    val = np.asarray(F['val'])
    eps = val[np.linspace(0, len(val) - 1, min(a.n_eps, len(val))).astype(int)]
    env = gym.make(ENV_IDS[task])
    w = env.unwrapped
    w.reset(seed=0)
    editor = PhysicsEditor(task, w.env.physics.model)
    A_ = action.shape[1] // FRAMESKIP
    n = H + a.horizon
    mults = [float(x) for x in a.mults.split(',')]

    def resim(e, th):
        r0 = int(O[e]) + a.t0
        w.env.reset()
        editor.m = w.env.physics.model
        editor.set(th)
        qp, qv = qpos_qvel(task, state[r0])
        w.set_state(qp, qv)
        frames, states, acts = [], [], []
        for k in range(n):
            frames.append(w.render(224, 224))
            ph = w.env.physics
            states.append(solver_state(task, ph.data.qpos, ph.data.qvel))
            act = action[r0 + k]
            acts.append(act)
            for j in range(FRAMESKIP):
                w.step(act[j * A_:(j + 1) * A_].astype(np.float32))
        return np.stack(frames), np.asarray(states, np.float32), np.asarray(acts, np.float32)

    def roll(z, acts, step):
        an = torch.tensor((acts - a_mu) / a_sd, device=dev)[None]
        hist = list(z[0, :H].unbind(0))
        for k in range(H - 1, n - 1):
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                nxt = step(torch.stack(hist[-H:])[None], an[:, k - H + 1:k + 1]).float()[0]
            hist.append(nxt)
        zz = torch.stack(hist)
        return decode(zz[:-1], zz[1:], torch.tensor(acts[:-1], device=dev))[H - 1:]  # predicted states H..n-1

    def lt_of(log_th):
        return ((torch.tensor(log_th, dtype=torch.float32, device=dev) - c_mu) / c_sd)[None]

    rows = {v: {'cf_err': [], 'ratio': [], 'cos': [], 'sign': []} for v in ('frozen', 'probe', 'oracle')}
    per_param = {nm: {v: {'ratio': [], 'cos': []} for v in ('frozen', 'probe', 'oracle')} for nm in names}
    for i, e in enumerate(eps):
        th0 = np.asarray(theta_all[int(O[e])], np.float64)
        fr0, st0, ac0 = resim(e, th0)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            z0 = wm.encode(torch.from_numpy(fr0)[None].to(dev)).float()
        base = {'frozen': roll(z0, ac0, lambda zh, ah: wm._step(zh, ah)),
                'oracle': roll(z0, ac0, lambda zh, ah: models['oracle'].step(zh, ah, lt_of(np.log(th0)))),
                'probe': roll(z0, ac0, lambda zh, ah: models['probe'].step(zh, ah, lt_of(lth_probe[e])))}
        for j in range(K):
            for m in mults:
                th1 = th0.copy()
                th1[j] = np.clip(th0[j] * m, 0.25, 4.0)
                lm = np.log(th1[j] / th0[j])
                fr1, st1, ac1 = resim(e, th1)
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    z1 = wm.encode(torch.from_numpy(fr1)[None].to(dev)).float()
                lp = lth_probe[e].copy()
                lp[j] += lm
                pred = {'frozen': roll(z1, ac1, lambda zh, ah: wm._step(zh, ah)),
                        'oracle': roll(z1, ac1, lambda zh, ah: models['oracle'].step(zh, ah, lt_of(np.log(th1)))),
                        'probe': roll(z1, ac1, lambda zh, ah: models['probe'].step(zh, ah, lt_of(lp)))}
                true_d = (st1[H:] - st0[H:]) / s_sd
                for v in rows:
                    pd = (pred[v] - base[v]) / s_sd
                    err = float(np.sqrt((((pred[v] - st1[H:]) / s_sd) ** 2).mean()))
                    tn, pn = np.linalg.norm(true_d), np.linalg.norm(pd)
                    ratio = float(pn / (tn + 1e-8))
                    cos = float((pd * true_d).sum() / (tn * pn + 1e-8))
                    big = np.abs(true_d) > 0.05
                    sign = float((np.sign(pd[big]) == np.sign(true_d[big])).mean()) if big.any() else np.nan
                    rows[v]['cf_err'].append(err)
                    rows[v]['ratio'].append(ratio)
                    rows[v]['cos'].append(cos)
                    rows[v]['sign'].append(sign)
                    per_param[names[j]][v]['ratio'].append(ratio)
                    per_param[names[j]][v]['cos'].append(cos)
        if i % 10 == 0:
            print(f'[cf] {task} episode {i + 1}/{len(eps)} ({time.time() - t0:.0f}s)', flush=True)

    def summ(x):
        x = np.asarray(x, float)
        x = x[~np.isnan(x)]
        return {'mean': float(x.mean()), 'median': float(np.median(x)), 'n': int(len(x))}
    out = {'task': task, 'wm': a.wm, 'tc_dir': a.tc_dir, 'seed': a.seed, 'theta_names': names,
           'horizon': a.horizon, 'mults': mults, 'n_eps': len(eps),
           'variants': {v: {k: summ(x) for k, x in r.items()} for v, r in rows.items()},
           'per_param': {nm: {v: {k: summ(x) for k, x in d.items()} for v, d in pp.items()}
                         for nm, pp in per_param.items()},
           'seconds': round(time.time() - t0, 1)}
    for v, r in out['variants'].items():
        print(f"[cf] {task} {v:7s} cf_err {r['cf_err']['mean']:.3f} ratio {r['ratio']['median']:.2f} "
              f"cos {r['cos']['mean']:.2f} sign {r['sign']['mean']:.2f}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    print(f'[done] {a.out}')


if __name__ == '__main__':
    main()

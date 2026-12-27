"""R11: physics that changes mid-episode (e.g. a payload is picked up).

New episodes (start states from held-out episodes): 40 steps at θ1, then one parameter jumps
(x0.5 or x2) and 40 more steps at θ2, smooth random actions as in gen_dmc.py. Encoded with the
frozen world model. Then:
  tracking    the label-free probe (trained on the normal training windows) is applied to a
              sliding window of the last C transitions; relative error of its θ vs the CURRENT
              true θ, per step relative to the switch
  prediction  5-step latent rollout error at each step after the switch, for
                frozen          original model
                probe_stale     θ-conditioned (probe variant), θ read before the switch
                probe_slide     same model, θ re-read from the latest window
                oracle          θ-conditioned (oracle variant), current true θ
(Planning after a switch: wm_plan.py --switch.)

  python scripts/realwm/r11_switch.py --task cartpole --data data/realwm/cartpole.h5 \
      --wm ckpt/realwm/lewm_cartpole --feats feats/lewm_cartpole.npz \
      --tc-dir ckpt/realwm/tc_lewm_cartpole --out runs/realwm/r11_switch/lewm_cartpole_s0.json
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
from controls import paired, train_probe  # noqa: E402
from counterfactual import qpos_qvel  # noqa: E402
from dmc_physics import ENV_IDS, SOLVERS  # noqa: E402
from gen_dmc import FRAMESKIP, PhysicsEditor, solver_state  # noqa: E402
from principle import C, to_t, windows  # noqa: E402
from theta_cond import ThetaWM, rollout  # noqa: E402

H = wm_models.HISTORY


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True, choices=sorted(ENV_IDS))
    ap.add_argument('--data', required=True)
    ap.add_argument('--wm', required=True)
    ap.add_argument('--feats', required=True)
    ap.add_argument('--tc-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-eps', type=int, default=100)
    ap.add_argument('--pre', type=int, default=40)
    ap.add_argument('--post', type=int, default=40)
    ap.add_argument('--horizon', type=int, default=5)
    ap.add_argument('--probe-steps', type=int, default=3000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device('cuda')
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(3000 + a.seed)
    task = a.task
    solver = SOLVERS[task]().to(dev)
    names = list(solver.theta_names)
    K, A_ = solver.theta_dim, solver.action_dim

    # probe on the normal training windows (as theta_cond.py)
    F = dict(np.load(a.feats, allow_pickle=True))
    Tr = to_t(windows(F, np.asarray(F['train']), stride=4), dev)
    scale = (Tr['sn'] - Tr['s']).reshape(-1, Tr['s'].shape[-1]).std(0).clamp_min(1e-6)
    x = paired(Tr).float()
    mu, sd = x.reshape(-1, x.shape[-1]).mean(0), x.reshape(-1, x.shape[-1]).std(0) + 1e-5
    probe = train_probe(solver, (x - mu) / sd, Tr, scale, a.probe_steps, a.seed, solver.raw_for(solver.theta_nominal))
    del Tr, x

    wm = wm_models.load(a.wm).to(dev).eval()
    meta = json.load(open(os.path.join(a.wm, 'meta.json')))
    a_mu = torch.tensor(meta['action_mean'], dtype=torch.float32, device=dev)
    a_sd = torch.tensor(meta['action_std'], dtype=torch.float32, device=dev)
    models = {}
    for v in ('probe', 'oracle'):
        ck = torch.load(os.path.join(a.tc_dir, f'{v}.pt'), map_location='cpu', weights_only=False)
        m = ThetaWM(wm, K).to(dev)
        m.load_state_dict(ck['state_dict'])
        models[v] = m.eval()
        c_mu, c_sd = ck['mu'].to(dev), ck['sd'].to(dev)

    # switch episodes in MuJoCo
    with h5py.File(a.data) as f:
        O = f['ep_offset'][:]
        state = f['state'][:]
    val = np.asarray(F['val'])
    env = gym.make(ENV_IDS[task])
    w = env.unwrapped
    w.reset(seed=0)
    editor = PhysicsEditor(task, w.env.physics.model)
    T = a.pre + a.post + 1
    N = a.n_eps
    th1 = np.exp(rng.uniform(np.log(0.5), np.log(2.0), (N, K)))
    jj = rng.integers(0, K, N)
    mult = np.where(rng.random(N) < 0.5, 0.5, 2.0)
    th2 = th1.copy()
    th2[np.arange(N), jj] = np.clip(th1[np.arange(N), jj] * mult, 0.25, 4.0)
    px = np.zeros((N, T, 224, 224, 3), np.uint8)
    act = np.zeros((N, T, FRAMESKIP * A_), np.float32)
    for e in range(N):
        w.env.reset()
        editor.m = w.env.physics.model
        editor.set(th1[e])
        qp, qv = qpos_qvel(task, state[int(O[val[e % len(val)]])])
        w.set_state(qp, qv)
        u = np.zeros(A_)
        for t in range(T):
            if t == a.pre:
                editor.set(th2[e])
            px[e, t] = w.render(224, 224)
            if t == T - 1:
                break
            for k in range(FRAMESKIP):
                u = np.clip(0.8 * u + 0.5 * rng.normal(size=A_), -1, 1)
                ac = u.copy()
                if task == 'cartpole':
                    ac[0] = np.clip(ac[0] - 0.4 * w.env.physics.data.qpos[0] - 0.2 * w.env.physics.data.qvel[0], -1, 1)
                act[e, t, k * A_:(k + 1) * A_] = ac
                w.step(ac.astype(np.float32))
        if e % 20 == 0:
            print(f'[r11] {task} episode {e}/{N} ({time.time() - t0:.0f}s)', flush=True)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        Z = torch.cat([wm.encode(torch.from_numpy(px[i:i + 8]).to(dev)).float() for i in range(0, N, 8)])
    del px
    Z = Z.half().float()  # rounded like the cached feats
    Aa = torch.tensor(act, device=dev)
    An = (Aa - a_mu) / a_sd
    with torch.no_grad():
        ZH = torch.cat([wm.predict_next(Z[i:i + 32], An[i:i + 32]) for i in range(0, N, 32)])

    def read(t_end):  # probe θ from the window of C transitions ending at t_end
        s = t_end - C
        f_ = paired({'z': Z[:, s:t_end], 'zn': Z[:, s + 1:t_end + 1], 'zh': ZH[:, s:t_end], 'a': Aa[:, s:t_end]})
        with torch.no_grad():
            return solver.bound(probe((f_ - mu) / sd))

    true_at = lambda t: torch.tensor(th1 if t < a.pre else th2, dtype=torch.float32, device=dev)  # noqa: E731
    offsets = list(range(max(-8, C - a.pre), a.post - a.horizon + 1))
    track, est = {}, {}
    for off in offsets:  # window ending at pre + off (covers transitions pre+off-C .. pre+off-1)
        t_end = a.pre + off
        th = read(t_end)
        est[off] = th
        cur = true_at(t_end - 1)
        rel = (th / cur - 1).abs()
        jmask = torch.zeros_like(rel, dtype=torch.bool)
        jmask[torch.arange(N), torch.as_tensor(jj, device=dev)] = True
        track[off] = {'rel_err_switched_param': float(rel[jmask].median()),
                      'rel_err_all': float(rel.median())}
    stale = est[0]  # read from the C transitions just before the switch
    lt = lambda th: (torch.log(th) - c_mu) / c_sd  # noqa: E731
    pred = {}
    with torch.no_grad():
        for off in range(0, a.post - a.horizon + 1):
            t = a.pre + off  # last true frame; predict t+1 .. t+horizon
            tgt = Z[:, t + 1:t + 1 + a.horizon]
            slide = est[off] if off in est else read(t)
            r = {}
            for v, f in (('frozen', lambda zh, ah, l: wm._step(zh, ah)),
                         ('probe_stale', lambda zh, ah, l: models['probe'].step(zh, ah, lt(stale))),
                         ('probe_slide', lambda zh, ah, l: models['probe'].step(zh, ah, lt(slide))),
                         ('oracle', lambda zh, ah, l: models['oracle'].step(zh, ah, lt(true_at(t))))):
                class M:  # adapter for theta_cond.rollout
                    step = staticmethod(f)
                out = rollout(M, Z, An, None, t, a.horizon)
                r[v] = float((out - tgt).pow(2).flatten(2).mean(-1).mean())
            pred[off] = r
    after = {v: float(np.mean([pred[o][v] for o in pred if o >= C])) for v in pred[0]}
    res = {'task': task, 'wm': a.wm, 'tc_dir': a.tc_dir, 'seed': a.seed, 'theta_names': names,
           'n_eps': N, 'pre': a.pre, 'post': a.post, 'horizon': a.horizon,
           'tracking': {str(k): v for k, v in track.items()},
           'prediction': {str(k): v for k, v in pred.items()},
           'prediction_after_window_refills': after,
           'seconds': round(time.time() - t0, 1)}
    print(f'[r11] {task} 5-step error once the window has refilled (>= {C} steps after): {after}', flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(f'[done] {a.out}')


if __name__ == '__main__':
    main()

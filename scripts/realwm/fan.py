"""R4: real "prediction fan" data (paper figure 4B): same start, two values of θ.

For a few held-out start states, re-simulate the recorded actions twice in
MuJoCo, once with a low and once with a high value of one parameter (others
at default), render, and encode. Then roll out from the same 3-frame start:
  truth        the re-simulated states
  frozen       the original world model, autoregressive in latent space
  conditioned  the θ-conditioned predictor (theta_cond.py --save-dir, oracle
               variant: it is given this clip's θ)
Latents are turned into states with a decoder s_{t+1} = dec(z_t, z_{t+1}, a_t)
trained on the real training episodes (as in principle.py E1), and states
into the plotted angle. The figure shows whether the frozen predictions
split when θ changes (they should not, if θ is unused) and whether the
conditioned ones do.

Run: python scripts/realwm/fan.py --task pendulum --data data/realwm/pendulum.h5 \
        --wm ckpt/realwm/lewm_pendulum --feats feats/lewm_pendulum.npz \
        --tc-dir ckpt/realwm/tc_lewm_pendulum --out runs/realwm/fan/lewm_pendulum.npz
"""

import argparse
import json
import os
import sys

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
from gen_dmc import FRAMESKIP, PhysicsEditor, solver_state  # noqa: E402
from principle import Decoder  # noqa: E402
from theta_cond import ThetaWM  # noqa: E402
from train_wm import episode_split  # noqa: E402

H = wm_models.HISTORY
DEFAULT_PARAM = {'pendulum': 'damping', 'cartpole': 'pole_mass'}


def angle(task, s):
    """Pole angle from a state vector (..., S)."""
    if task == 'pendulum':
        return np.arctan2(s[..., 1], s[..., 0])
    if task == 'cartpole':
        return np.arctan2(s[..., 2], s[..., 1])
    raise ValueError(task)


def train_decoder(F, dev, steps=8000):
    tr = np.asarray(F['train'])
    z = torch.tensor(np.asarray(F['z'][tr], np.float32), device=dev)
    a = torch.tensor(np.asarray(F['action'][tr], np.float32), device=dev)
    s = torch.tensor(np.asarray(F['state'][tr], np.float32), device=dev)
    z0, z1, a0, s1 = (x.reshape(-1, x.shape[-1]) for x in (z[:, :-1], z[:, 1:], a[:, :-1], s[:, 1:]))
    st = {'z': (z0.mean(0), z0.std(0) + 1e-5), 'a': (a0.mean(0), a0.std(0) + 1e-5),
          's': (s1.mean(0), s1.std(0) + 1e-6)}

    def inp(za, zb, aa):
        return torch.cat([(za - st['z'][0]) / st['z'][1], (zb - st['z'][0]) / st['z'][1],
                          (aa - st['a'][0]) / st['a'][1]], -1)
    dec = Decoder(2 * z0.shape[1] + a0.shape[1], s1.shape[1]).to(dev)
    opt = torch.optim.AdamW(dec.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    y = (s1 - st['s'][0]) / st['s'][1]
    for _ in range(steps):
        i = torch.randint(0, len(z0), (1024,), device=dev)
        loss = (dec(inp(z0[i], z1[i], a0[i])) - y[i]).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    dec.eval()

    def decode(za, zb, aa):
        with torch.no_grad():
            return (dec(inp(za, zb, aa)) * st['s'][1] + st['s'][0]).cpu().numpy()
    return decode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True, choices=sorted(DEFAULT_PARAM))
    ap.add_argument('--data', required=True)
    ap.add_argument('--wm', required=True)
    ap.add_argument('--feats', required=True)
    ap.add_argument('--tc-dir', default=None, help='theta_cond.py --save-dir (oracle.pt)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--param', default=None)
    ap.add_argument('--lo', type=float, default=0.5)
    ap.add_argument('--hi', type=float, default=2.0)
    ap.add_argument('--n-starts', type=int, default=4)
    ap.add_argument('--t0', type=int, default=10)
    ap.add_argument('--horizon', type=int, default=12)
    ap.add_argument('--size', type=int, default=224)
    args = ap.parse_args()
    dev = torch.device('cuda')
    task = args.task
    names = list(SOLVERS[task].theta_names)
    pj = names.index(args.param or DEFAULT_PARAM[task])

    F = dict(np.load(args.feats, allow_pickle=True))
    decode = train_decoder(F, dev)
    wm = wm_models.load(args.wm).to(dev).eval()
    meta = json.load(open(os.path.join(args.wm, 'meta.json')))
    a_mu, a_sd = np.array(meta['action_mean'], np.float32), np.array(meta['action_std'], np.float32)
    cond = None
    if args.tc_dir:
        ck = torch.load(os.path.join(args.tc_dir, 'oracle.pt'), map_location='cpu', weights_only=False)
        cond = ThetaWM(wm, len(names)).to(dev)
        cond.load_state_dict(ck['state_dict'])
        cond.eval()
        c_mu, c_sd = ck['mu'].to(dev), ck['sd'].to(dev)

    with h5py.File(args.data) as f:
        L, O = f['ep_len'][:], f['ep_offset'][:]
        state, action = f['state'][:], f['action'][:]
    _, val = episode_split(len(L))
    starts = val[np.linspace(0, len(val) - 1, args.n_starts).astype(int)]
    env = gym.make(ENV_IDS[task])
    w = env.unwrapped
    w.reset(seed=0)
    editor = PhysicsEditor(task, w.env.physics.model)
    A = action.shape[1] // FRAMESKIP
    n = H + args.horizon  # frames per clip
    res = {'task': task, 'param': names[pj], 'lo': args.lo, 'hi': args.hi, 'episodes': starts,
           'dt_steps': np.arange(n)}
    for tag, mult in (('lo', args.lo), ('hi', args.hi)):
        th = np.ones(len(names))
        th[pj] = mult
        true_ang, froz_ang, cond_ang = [], [], []
        for e in starts:
            r0 = int(O[e]) + args.t0
            w.env.reset()
            editor.m = w.env.physics.model
            editor.set(th)
            qp, qv = qpos_qvel(task, state[r0])
            w.set_state(qp, qv)
            frames, states, acts = [], [], []
            for k in range(n):
                frames.append(w.render(args.size, args.size))
                ph = w.env.physics
                states.append(solver_state(task, ph.data.qpos, ph.data.qvel))
                a = action[r0 + k]
                acts.append(a)
                for j in range(FRAMESKIP):
                    w.step(a[j * A:(j + 1) * A].astype(np.float32))
            states = np.asarray(states, np.float32)
            acts = np.asarray(acts, np.float32)
            an = torch.tensor((acts - a_mu) / a_sd, device=dev)[None]
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                z = wm.encode(torch.from_numpy(np.stack(frames))[None].to(dev)).float()  # (1, n, D)

            def roll(step):
                hist = list(z[0, :H].unbind(0))
                for k in range(H - 1, n - 1):
                    with torch.no_grad():
                        nxt = step(torch.stack(hist[-H:])[None], an[:, k - H + 1:k + 1]).float()[0]
                    hist.append(nxt)
                zz = torch.stack(hist)
                return decode(zz[:-1], zz[1:], torch.tensor(acts[:-1], device=dev))  # states 1..n-1

            froz = roll(lambda zh, ah: wm._step(zh, ah))
            true_ang.append(angle(task, states))
            froz_ang.append(np.concatenate([angle(task, states[:1]), angle(task, froz)]))
            if cond is not None:
                lt = ((torch.tensor(np.log(th), dtype=torch.float32, device=dev) - c_mu) / c_sd)[None]
                cnd = roll(lambda zh, ah: cond.step(zh, ah, lt))
                cond_ang.append(np.concatenate([angle(task, states[:1]), angle(task, cnd)]))
        res[f'true_{tag}'] = np.asarray(true_ang)
        res[f'frozen_{tag}'] = np.asarray(froz_ang)
        if cond is not None:
            res[f'cond_{tag}'] = np.asarray(cond_ang)
    # summary numbers: how far apart do lo and hi end up?
    split = {k: float(np.abs(res[f'{k}_hi'][:, H:] - res[f'{k}_lo'][:, H:]).mean())
             for k in ('true', 'frozen', 'cond') if f'{k}_lo' in res}
    res['split_mean_abs_angle'] = json.dumps(split)
    print('[fan] lo/hi split (mean |Δangle| after the history):', split, flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, **res)
    print(f'[fan] wrote {args.out}')


if __name__ == '__main__':
    main()

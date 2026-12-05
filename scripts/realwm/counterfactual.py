"""Counterfactual next frames for the decoder-free tracking check (E3b).

For every transition of the validation episodes: restore the recorded
MuJoCo state, apply the recorded action block with DEFAULT theta (and, as
a sanity check, with the TRUE theta), render, and encode with each world
model. Only pooled latents are saved (frames are not stored: disk).

Output per world model: <out_dir>/<name>.npz with
  znom (Ev, T-1, D)  latent of the next frame under default theta
  zrt  (Ev, T-1, D)  latent of the next frame re-simulated with true theta
  episodes (Ev,)     dataset episode indices (= the val split)

Run: python scripts/realwm/counterfactual.py --task reacher \
        --data data/realwm/reacher.h5 --wm lewm_reacher=ckpt/realwm/lewm_reacher \
        --out-dir feats_cf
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
from dmc_physics import ENV_IDS  # noqa: E402
from gen_dmc import FRAMESKIP, PhysicsEditor  # noqa: E402
from train_wm import episode_split  # noqa: E402


def qpos_qvel(task, s):
    if task == 'pendulum':
        return np.array([np.arctan2(s[1], s[0])]), np.array([s[2]])
    if task == 'cartpole':
        return np.array([s[0], np.arctan2(s[2], s[1])]), s[3:5].astype(float)
    return (np.array([np.arctan2(s[1], s[0]), np.arctan2(s[3], s[2])]),
            s[4:6].astype(float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--wm', action='append', required=True, help='name=ckpt_dir')
    ap.add_argument('--out-dir', default='feats_cf')
    ap.add_argument('--size', type=int, default=224)
    ap.add_argument('--limit', type=int, default=None, help='test: first N val eps')
    args = ap.parse_args()
    dev = torch.device('cuda')
    with h5py.File(args.data) as f:
        L, O = f['ep_len'][:], f['ep_offset'][:]
        state, action, theta = f['state'][:], f['action'][:], f['theta'][:]
    T = int(L[0])
    _, val = episode_split(len(L))
    if args.limit:
        val = val[:args.limit]
    wms = {}
    for spec in args.wm:
        name, path = spec.split('=', 1)
        wm = wm_models.load(path).to(dev).eval()
        meta = os.path.join(path, 'meta.json')
        m = json.load(open(meta)) if os.path.exists(meta) else {}
        a_mean = np.array(m.get('action_mean', action.mean(0)))
        a_std = np.array(m.get('action_std', action.std(0) + 1e-6))
        wms[name] = (wm, a_mean, a_std)
    env = gym.make(ENV_IDS[args.task])
    w = env.unwrapped
    w.reset(seed=0)
    editor = PhysicsEditor(args.task, w.env.physics.model)
    A = action.shape[1] // FRAMESKIP
    out = {n: {'znom': [], 'zrt': []} for n in wms}
    t0 = time.time()
    for k, e in enumerate(val):
        rows = np.arange(O[e], O[e] + T)
        frames = {'nom': [], 'rt': []}
        for t in range(T - 1):
            r = rows[t]
            for key, th in (('nom', np.ones(theta.shape[1])), ('rt', theta[r])):
                w.env.reset()                      # fresh step counter
                editor.m = w.env.physics.model
                editor.set(th)
                qp, qv = qpos_qvel(args.task, state[r])
                w.set_state(qp, qv)
                for j in range(FRAMESKIP):
                    w.step(action[r, j * A:(j + 1) * A].astype(np.float32))
                frames[key].append(w.render(args.size, args.size))
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for n, (wm, _, _) in wms.items():
                for key, dst in (('nom', 'znom'), ('rt', 'zrt')):
                    px = torch.from_numpy(np.stack(frames[key]))[None].to(dev)
                    out[n][dst].append(wm.pool(wm.encode(px))[0].float().cpu().half())
        if k % 20 == 0:
            print(f'[cf] {args.task} {k}/{len(val)} {time.time() - t0:.0f}s', flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    for n in wms:
        np.savez(os.path.join(args.out_dir, f'{n}.npz'),
                 znom=torch.stack(out[n]['znom']).numpy(),
                 zrt=torch.stack(out[n]['zrt']).numpy(), episodes=val)
        print(f'[cf] wrote {args.out_dir}/{n}.npz')


if __name__ == '__main__':
    main()

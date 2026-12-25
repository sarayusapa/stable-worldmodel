"""R9: where is θ lost inside the predictor and along its own rollouts?

Two sweeps on a frozen LeWM / PLDM (latent-vector models), held-out episodes:

A  predictor depth. For every step t the predictor reads the history z[t-2..t] with actions and
   predicts z[t+1]. We record, at the last history position, the input latent z_t, the output of
   each of the 6 transformer blocks, and the final prediction zh[t]. Feature per context step =
   that vector (+ the action). Question: does θ survive from the input to the output?
B  rollout depth. Latents imagined k steps ahead (autoregressive from true history, k = 0 is the
   real latent): feature per context step = [zk_t, a_t, zk_{t+1}]. Question: is θ still readable
   from the model's own imagined trajectories?

Readouts per feature set (3000 steps each, same windows as controls.py):
  probe   the paper's label-free probe (trained only through the physics equation): % of the
          default-physics error removed on the query steps
  r2      analysis only (uses θ labels): MLP on the context-mean feature -> log θ, held-out R²

  python scripts/realwm/r9_where.py --wm ckpt/realwm/lewm_cartpole --feats feats/lewm_cartpole.npz \
      --out runs/realwm/r9_where/lewm_cartpole_s0.json
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

import wm_models  # noqa: E402
from controls import train_probe  # noqa: E402
from dmc_physics import SOLVERS  # noqa: E402
from principle import C, W, pw_rmse, r2, standardize, to_t, train_mlp, windows  # noqa: E402

H = wm_models.HISTORY


@torch.no_grad()
def layer_feats(wm, Z, A, chunk=128):
    """Z (E,T,D) latents, A (E,T,act) normalised actions -> dict name -> (E, T-1, d)."""
    blocks = wm.m.predictor.transformer.layers
    store = {}
    hooks = [b.register_forward_hook(lambda m, i, o, j=j: store.__setitem__(j, o)) for j, b in enumerate(blocks)]
    E, T = Z.shape[:2]
    out = {k: [] for k in ['input'] + [f'block{j + 1}' for j in range(len(blocks))] + ['output']}
    for c in range(0, E, chunk):
        z, a = Z[c:c + chunk], A[c:c + chunk]
        per = {k: [] for k in out}
        for t in range(T - 1):
            lo = max(0, t - H + 1)
            pred = wm._step(z[:, lo:t + 1], a[:, lo:t + 1])
            per['input'].append(z[:, t])
            for j in range(len(blocks)):
                per[f'block{j + 1}'].append(store[j][:, -1].float())
            per['output'].append(pred.float())
        for k in out:
            out[k].append(torch.stack(per[k], 1).cpu())
    for h in hooks:
        h.remove()
    return {k: torch.cat(v).numpy() for k, v in out.items()}


@torch.no_grad()
def rollout_latents(wm, Z, A, ks, chunk=256):
    """zk[t] = latent at t imagined k steps ahead from true history up to t-k (k=0: real)."""
    E, T, D = Z.shape
    out = {k: Z.cpu().numpy().copy() for k in ks}
    kmax = max(ks)
    for c in range(0, E, chunk):
        z, a = Z[c:c + chunk], A[c:c + chunk]
        for t0 in range(H - 1, T - 1):  # start of the rollout (last true frame)
            hist = list(z[:, t0 - H + 1:t0 + 1].unbind(1))
            for j in range(1, kmax + 1):
                t = t0 + j
                if t >= T:
                    break
                ah = a[:, t - H:t]
                nxt = wm._step(torch.stack(hist[-H:], 1), ah).float()
                hist.append(nxt)
                if j in out and j > 0:
                    out[j][c:c + chunk, t] = nxt.cpu().numpy()
    for k in ks:  # same steps for every k: those with a kmax-step rollout (fair comparison)
        out[k][:, :kmax + H - 1] = np.nan
    return out


def win_feats(X, w):
    """Per-window context features (N, C, d) from per-step X (E, T', d), aligned with windows()."""
    return np.stack([X[e, st:st + C] for e, st in zip(w['ep'], w['st'])])


def windows_st(F, eps, stride):
    w = windows(F, eps, stride)
    T = F['state'].shape[1]
    w['st'] = np.concatenate([np.arange(0, T - W + 1, stride) for _ in eps])
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wm', required=True)
    ap.add_argument('--feats', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--probe-steps', type=int, default=3000)
    ap.add_argument('--ks', default='0,1,2,4,8')
    a = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(a.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    F = dict(np.load(a.feats, allow_pickle=True))
    task = str(F['task'])
    solver = SOLVERS[task]().to(dev)
    names = list(solver.theta_names)
    wm = wm_models.load(a.wm).to(dev).eval()
    meta = json.load(open(os.path.join(a.wm, 'meta.json')))
    act = (np.asarray(F['action'], np.float32) - np.array(meta['action_mean'], np.float32)) \
        / np.array(meta['action_std'], np.float32)
    Z = torch.tensor(np.asarray(F['z'], np.float32), device=dev)
    A = torch.tensor(act, device=dev)

    tr = windows_st(F, np.asarray(F['train']), stride=4)
    va = windows_st(F, np.asarray(F['val']), stride=W)
    Tr, Va = to_t({k: v for k, v in tr.items() if k != 'st'}, dev), to_t({k: v for k, v in va.items() if k != 'st'}, dev)
    q = slice(C, W - 1)
    scale = (Tr['sn'] - Tr['s']).reshape(-1, Tr['s'].shape[-1]).std(0).clamp_min(1e-6)
    nom = solver.theta_nominal.expand(len(Va['s']), -1)

    def sub(theta):
        th = theta[:, None].expand(-1, W - 1, -1)
        with torch.no_grad():
            return pw_rmse(solver(Va['s'], Va['a'], th)[:, q], Va['sn'][:, q], scale, Va['mask'][:, q])
    e_def = float(sub(nom).mean())
    lt_tr = torch.tensor(np.log(tr['theta']), device=dev)
    lt_va = np.log(va['theta'])

    def readouts(Xtr, Xva, tag):
        ok_tr = ~np.isnan(Xtr).any((1, 2))
        ok_va = ~np.isnan(Xva).any((1, 2))
        xtr, xva = standardize(torch.tensor(Xtr[ok_tr], device=dev), torch.tensor(Xva[ok_va], device=dev))
        sub_tr = {k: v[torch.as_tensor(ok_tr, device=dev)] for k, v in Tr.items()}
        probe = train_probe(solver, xtr, sub_tr, scale, a.probe_steps, a.seed, solver.raw_for(solver.theta_nominal))
        with torch.no_grad():
            th = torch.cat([solver.bound(probe(xva[i:i + 512].float())) for i in range(0, len(xva), 512)])
        full = nom.clone()
        full[torch.as_tensor(ok_va, device=dev)] = th
        e = sub(full)[torch.as_tensor(ok_va, device=dev)]
        e0 = sub(nom)[torch.as_tensor(ok_va, device=dev)]
        torch.manual_seed(a.seed)
        mlp = nn.Sequential(nn.Linear(xtr.shape[-1], 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(),
                            nn.Linear(256, len(names))).to(dev)
        train_mlp(mlp, xtr.mean(1), lt_tr[torch.as_tensor(ok_tr, device=dev)], steps=a.probe_steps)
        with torch.no_grad():
            pr = mlp(xva.mean(1)).cpu().numpy()
        res = {'probe_removed_pct': float(100 * (1 - e.mean() / e0.mean())),
               'probe_error': float(e.mean()), 'default_error': float(e0.mean()),
               'r2_log_theta': dict(zip(names, [float(x) for x in r2(pr, lt_va[ok_va])])),
               'n_val_windows': int(ok_va.sum())}
        print(f"[r9] {tag:10s} removed {res['probe_removed_pct']:6.1f}%  R² {res['r2_log_theta']} "
              f"({time.time() - t0:.0f}s)", flush=True)
        return res

    out = {'task': task, 'wm': a.wm, 'kind': wm.kind, 'seed': a.seed, 'theta_names': names,
           'default_error': e_def, 'layers': {}, 'rollout': {}}
    # A) predictor depth
    LF = layer_feats(wm, Z, A)
    for name, X in LF.items():
        Xa = np.concatenate([X, act[:, :X.shape[1]]], -1)
        out['layers'][name] = readouts(win_feats(Xa, tr), win_feats(Xa, va), name)
    del LF
    # B) rollout depth (pairs of consecutive imagined latents + action)
    ks = [int(k) for k in a.ks.split(',')]
    RL = rollout_latents(wm, Z, A, ks)
    for k in ks:
        X = RL[k]
        Xp = np.concatenate([X[:, :-1], act[:, :-1], X[:, 1:]], -1)
        out['rollout'][str(k)] = readouts(win_feats(Xp, tr), win_feats(Xp, va), f'roll k={k}')
    out['seconds'] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    print(f'[done] {a.out}')


if __name__ == '__main__':
    main()

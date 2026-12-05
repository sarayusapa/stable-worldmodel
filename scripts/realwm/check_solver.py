"""Experiment 0 quick check: dmc_physics solver vs real MuJoCo rows."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import h5py, numpy as np, torch
from dmc_physics import SOLVERS

path = sys.argv[1]
with h5py.File(path) as f:
    task = f.attrs['task']
    st, act, th, lim = f['state'][:], f['action'][:], f['theta'][:], f['limit'][:]
    L, O = f['ep_len'][:], f['ep_offset'][:]
sol = SOLVERS[task]().double()
idx = np.concatenate([np.arange(o, o + l - 1) for o, l in zip(O, L)])
ok = idx[lim[idx] == 0]
S, A, TH, SN = (torch.tensor(x[ok]).double() for x in (st, act, th, st))
SN = torch.tensor(st[ok + 1]).double()
scale = (SN - S).std(0).clamp_min(1e-8)
r = lambda p: float((((p - SN) / scale) ** 2).mean().sqrt())
print(task, 'rows', len(ok), 'limit-excluded', len(idx) - len(ok))
print('  copy', round(r(S), 4), 'default', round(r(sol(S, A, torch.ones_like(TH))), 4),
      'true', round(r(sol(S, A, TH)), 6))

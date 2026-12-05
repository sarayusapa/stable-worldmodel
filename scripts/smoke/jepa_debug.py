"""Why does Path A fail in JEPA mode? Per-epoch diagnostics.

Logs, per epoch: loss_a / loss_jepa / loss_sigreg, pre-clip gradient norm
of each module, and on validation: Path A RMSE vs persistence (normalised
units, query transitions) plus a ridge read-out of s_next from the
flattened predicted latent z_hat (is the state even *in* the latent?).

--clip global : the training script's behaviour (clip all params to 1.0)
--clip split  : clip trunk and readout/probe groups separately
--clip none   : no clipping

Run: python scripts/smoke/jepa_debug.py --objective jepa --clip global
"""

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from decodability import bench_cfg  # noqa: E402

from stable_worldmodel.wm.physwm import (  # noqa: E402
    BENCHMARKS,
    build_datasets,
    build_physwm,
    collect_stats,
    physwm_loss,
)


def gnorm(params):
    g = [p.grad.detach().float().norm() for p in params if p.grad is not None]
    return float(torch.stack(g).norm()) if g else 0.0


@torch.no_grad()
def evaluate(model, loader, device, ctx_len):
    model.eval()
    Z, S, A, P = [], [], [], []
    for b in loader:
        b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in b.items()}
        out = model(b)
        q = slice(ctx_len, None)
        A.append(out['state_a'][:, q].float())
        S.append(out['target'][:, q].float())
        P.append(model.state_norm.norm(b['state'][:, :-1])[:, q].float())
        Z.append(out['z_hat'][:, :-1][:, q].float().flatten(2))
    A, S, P, Z = (torch.cat(x) for x in (A, S, P, Z))
    rm = lambda x: float((x - S).pow(2).mean().sqrt())
    return rm(A), rm(P), Z.flatten(0, 1), S.flatten(0, 1)


def ridge_r2(Ztr, Str, Zva, Sva, lam=1.0):
    mu, sd = Ztr.mean(0), Ztr.std(0).clamp_min(1e-6)
    X = (Ztr - mu) / sd
    X = torch.cat([X, torch.ones(len(X), 1, device=X.device)], 1)
    W = torch.linalg.solve(X.T @ X + lam * torch.eye(X.shape[1], device=X.device),
                           X.T @ Str)
    Xv = torch.cat([(Zva - mu) / sd, torch.ones(len(Zva), 1, device=X.device)], 1)
    pred = Xv @ W
    r2 = 1 - (pred - Sva).pow(2).sum(0) / (Sva - Sva.mean(0)).pow(2).sum(0)
    return [round(float(v), 3) for v in r2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--objective', default='jepa')
    ap.add_argument('--clip', default='global', choices=['global', 'split', 'none'])
    ap.add_argument('--alpha', type=float, default=0.0)
    ap.add_argument('--episodes', type=int, default=1024)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--sigreg-weight', type=float, default=0.09)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--sigreg-mode', default='pooled')
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    cfg = bench_cfg(args.episodes, 48, window=16)
    cfg['objective'] = args.objective
    cfg['jepa'] = {'pred_weight': 1.0, 'sigreg_weight': args.sigreg_weight,
                   'sigreg_mode': args.sigreg_mode}
    tr, va = build_datasets(cfg, seed=args.seed)
    spec = BENCHMARKS['pokeworld']
    model = build_physwm(cfg, spec['state_dim'], spec['action_dim'])
    s, a = collect_stats(tr)
    model.fit_normalizers(s, a)
    model.to(device)
    tl = DataLoader(tr, batch_size=32, shuffle=True)
    vl = DataLoader(va, batch_size=64, shuffle=False)
    tl_eval = DataLoader(tr, batch_size=64, shuffle=False)

    groups = {
        'encoder': list(model.encoder.parameters()),
        'predictor': list(model.predictor.parameters())
        + list(getattr(model, 'action_encoder', torch.nn.Module()).parameters()),
        'readout': list(model.state_decoder.parameters()),
        'probe': list(model.probe.parameters()),
    }
    trunk = groups['encoder'] + groups['predictor']
    heads = groups['readout'] + groups['probe']
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=3e-4, weight_decay=1e-4)
    ctx_len = cfg['probe_context']
    print(f'objective={args.objective} clip={args.clip} alpha={args.alpha} '
          f'sigreg={args.sigreg_weight} mode={args.sigreg_mode} ep={args.episodes}', flush=True)

    for ep in range(args.epochs):
        model.train()
        acc = {}
        for i, b in enumerate(tl):
            b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in b.items()}
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(b)
                L = physwm_loss(out, alpha=args.alpha, beta=0.0,
                                sigreg_weight=args.sigreg_weight)
            opt.zero_grad(set_to_none=True)
            L['loss'].backward()
            norms = {k: gnorm(v) for k, v in groups.items()}
            norms['total'] = gnorm(list(model.parameters()))
            if args.clip == 'global':
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            elif args.clip == 'split':
                torch.nn.utils.clip_grad_norm_(trunk, 1.0)
                torch.nn.utils.clip_grad_norm_(heads, 1.0)
            opt.step()
            for k in ('loss_a', 'loss_jepa', 'loss_sigreg'):
                acc[k] = acc.get(k, 0) + float(L[k])
            for k, v in norms.items():
                acc['g_' + k] = acc.get('g_' + k, 0) + v
        n = i + 1
        line = ' '.join(f'{k} {v / n:.3g}' for k, v in acc.items())
        if ep % 4 == 3 or ep == args.epochs - 1 or ep == 0:
            pa, pp, Zv, Sv = evaluate(model, vl, device, ctx_len)
            _, _, Zt, St = evaluate(model, tl_eval, device, ctx_len)
            r2 = ridge_r2(Zt[:20000], St[:20000], Zv, Sv)
            line += (f' || val pathA {pa:.3f} persist {pp:.3f}'
                     f' | ridge(z_hat->s_next) R2 x,y,vx,vy,touch {r2}')
        print(f'ep {ep}: {line}', flush=True)


if __name__ == '__main__':
    main()

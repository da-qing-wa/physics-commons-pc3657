"""Levenberg–Marquardt on the FDU3 residual vector (Y, Z for all orientations) plus channel-penalty rows.

Uses search.Param parametrisations. Jacobian via torch.func.jacfwd; optional random row subsampling of Z
(fixed per run) for large q.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch
from torch.func import jacfwd
import fdu, search

DT = fdu.DT


def resvec(U, q, c, w, rows=None):
    r = fdu.residuals(U, q)
    parts = [r[k].reshape(-1) for k in ("Y_U", "Y_SUS", "Z_U", "Z_SUS", "Z_UT", "Z_SUTS")]
    v = torch.cat(parts)
    v = torch.cat([v.real, v.imag])
    if rows is not None:
        v = v[rows]
    cu = torch.linalg.norm(r["chan_U"]); cs = torch.linalg.norm(r["chan_SUS"])
    pen = torch.sqrt(torch.tensor(w, dtype=torch.float64)) * torch.stack([torch.relu(c - cu), torch.relu(c - cs)])
    return torch.cat([v, pen]), cu, cs


def lm(par, x, q, c, w, iters=200, mu=1e-3, rows=None, verbose=False):
    f = lambda x: resvec(par.build(x), q, c, w, rows)[0]
    r = f(x); cost = float(r @ r)
    for it in range(iters):
        J = jacfwd(f)(x)
        g = J.T @ r
        H = J.T @ J
        improved = False
        for _ in range(12):
            A = H + mu * torch.diag(torch.diag(H) + 1e-12)
            try:
                dx = -torch.linalg.solve(A, g)
            except Exception:
                mu *= 10; continue
            xn = x + dx
            rn = f(xn); cn = float(rn @ rn)
            if cn < cost:
                x, r, cost = xn, rn, cn
                mu = max(mu / 3, 1e-12)
                improved = True
                break
            mu *= 4
        if verbose and it % 10 == 0:
            print(f"   it {it} cost {cost:.6e} mu {mu:.1e}", flush=True)
        if not improved or cost < 1e-26:
            break
    return x, cost


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="zeroblock")
    ap.add_argument("--q", type=int, default=3)
    ap.add_argument("--seeds", default="0:4")
    ap.add_argument("--c", type=float, default=0.1)
    ap.add_argument("--w", type=float, default=1e4)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--u0", default="")
    ap.add_argument("--hscale", type=float, default=0.05)
    ap.add_argument("--subsample", type=float, default=1.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    search.NEAR_U0 = a.u0
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    par = search.Param(a.kind, a.q)
    lo, hi = map(int, a.seeds.split(":"))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    nfull = 2 * (2 * a.q ** 8 + 4 * a.q ** 10)
    for s in range(lo, hi):
        g = torch.Generator().manual_seed(s)
        x = a.scale * torch.randn(par.size, generator=g, dtype=torch.float64)
        if a.kind == "near":
            x[4 * a.q * a.q:] *= a.hscale / a.scale
        rows = None
        if a.subsample < 1:
            rows = torch.randperm(nfull, generator=g)[: int(a.subsample * nfull)]
        t = time.time()
        x, cost = lm(par, x, a.q, a.c, a.w, a.iters, rows=rows, verbose=True)
        with torch.no_grad():
            U = par.build(x)
            r = fdu.residuals(U, a.q)
            res = sum(float((v.abs() ** 2).sum()) for k, v in r.items() if k[0] in "YZ")
        row = dict(seed=s, cost=cost, res=res, chanU=float(torch.linalg.norm(r["chan_U"])),
                   chanSUS=float(torch.linalg.norm(r["chan_SUS"])), time=round(time.time() - t, 1))
        print(json.dumps(row), flush=True)
        if a.out:
            np.save(os.path.join(a.out, f"lm_{a.kind}_q{a.q}_s{s}.npy"), U.numpy())

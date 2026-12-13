"""Find q=3 DU2 gates (X_U = X_SUS = 0) that are not DU (|R_U|,|R_SUS| >= c) and report Λ/Ψ spectra."""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
import fdu, search
from chan_spectra import chans
torch.set_num_threads(4)
q, n = 3, 9
c = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
par = search.Param("full", q)
for s in range(int(sys.argv[2]) if len(sys.argv) > 2 else 6):
    g = torch.Generator().manual_seed(s)
    x = torch.randn(par.size, generator=g, dtype=torch.float64).requires_grad_()
    def lossf():
        U = par.build(x); L = 0; pen = 0
        for o in ("U", "SUS"):
            F, P, E, R, d = fdu.tensors(fdu.orient(U, q, o), q)
            X = torch.einsum("abj,cj->abc", P, R)
            L = L + (X.abs() ** 2).sum()
            pen = pen + torch.relu(c - torch.linalg.norm(R)) ** 2
        return L + 1e4 * pen, L
    opt = torch.optim.LBFGS([x], lr=1, max_iter=2000, tolerance_grad=1e-14, tolerance_change=1e-16,
                            history_size=50, line_search_fn="strong_wolfe")
    def cl():
        opt.zero_grad(); L, _ = lossf(); L.backward(); return L
    opt.step(cl)
    with torch.no_grad():
        U = par.build(x); _, Lx = lossf()
        Rn = [float(torch.linalg.norm(fdu.tensors(fdu.orient(U, q, o), q)[3])) for o in ("U", "SUS")]
        s_ = fdu.summary(U.numpy(), q)
        res = sum(v ** 2 for k, v in s_.items() if k[0] in "YZ")
        L, P = chans(U.numpy(), q)
        print(json.dumps(dict(seed=s, X2=float(Lx), R=Rn, fdu3res=res,
              Lam_sv=np.round(np.linalg.svd(L, compute_uv=False), 4).tolist(),
              Psi_sv=np.round(np.linalg.svd(P, compute_uv=False), 4).tolist())), flush=True)

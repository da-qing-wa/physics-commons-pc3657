"""Gauss–Newton (pseudo-inverse) refinement of a q=4 FDU3 candidate, with fresh random row subsamples each step.
Usage: refine_gn.py in.npy out.npy [nrows]. Reports full residual, dist01, channels and Λ/Ψ spectra."""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
from torch.func import jvp
import fdu, search
import test_conjecture_H as T
from tangent_c1 import ptrace_out

q, n = 4, 16
U0 = torch.tensor(np.load(sys.argv[1]))
NR = int(sys.argv[3]) if len(sys.argv) > 3 else 200000

def fullvec(U):
    r = fdu.residuals(U, q)
    v = torch.cat([r[k].reshape(-1) for k in ("Y_U", "Y_SUS", "Z_U", "Z_SUS", "Z_UT", "Z_SUTS")])
    return torch.cat([v.real, v.imag]), r

def spectra(U):
    out = {}
    for o in ("U", "SUS"):
        V = fdu.orient(U, q, o).reshape(n, n)
        for keep, nm in ((True, "Lam"), (False, "Psi")):
            out[f"{nm}_{o}"] = np.round(torch.linalg.svdvals(ptrace_out(V, keep)).numpy()[:6], 10).tolist()
    return out

g = torch.Generator().manual_seed(0)
U = U0.clone()
with torch.no_grad():
    v, r = fullvec(U)
print(json.dumps(dict(it=-1, res=float(v @ v), dist01=float(T.dist01(U)))), flush=True)
M = v.numel()
for it in range(12):
    rows = torch.randint(0, M, (NR,), generator=g)
    f = lambda x: fullvec(U @ search.su_from(x, n))[0][rows]
    x0 = torch.zeros(n * n, dtype=torch.float64)
    with torch.no_grad():
        r0 = f(x0)
    cols = []
    for k in range(n * n):
        e = torch.zeros(n * n, dtype=torch.float64); e[k] = 1
        cols.append(jvp(f, (x0,), (e,))[1])
    J = torch.stack(cols, 1)
    dx = torch.linalg.lstsq(J, -r0, rcond=1e-9, driver="gelsd").solution
    with torch.no_grad():
        Un = U @ search.su_from(dx, n)
        v, r = fullvec(Un)
    U = Un
    print(json.dumps(dict(it=it, res=float(v @ v), step=float(torch.linalg.norm(dx)), dist01=float(T.dist01(U)),
                          chanU=float(torch.linalg.norm(r["chan_U"])), chanSUS=float(torch.linalg.norm(r["chan_SUS"])))), flush=True)
    if float(v @ v) < 1e-27:
        break
np.save(sys.argv[2], U.numpy())
print(json.dumps(spectra(U)))
print("unitarity defect", float((U.conj().T @ U - torch.eye(n, dtype=U.dtype)).abs().max()))

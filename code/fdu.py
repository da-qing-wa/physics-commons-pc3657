"""Residuals of the FDU3 conditions exactly as defined in PC-3657 task.md (torch, complex128).

Conventions: U is a (q^2 x q^2) matrix, U[q*a+b, q*c+d] = U_{ab,cd}.
Folded leg index a = (a0, a1) -> q*a0 + a1.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import torch

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
DT = torch.complex128


def orient(U, q, name):
    T = U.reshape(q, q, q, q)
    if name == "U":
        V = T
    elif name == "SUS":
        V = T.permute(1, 0, 3, 2)
    elif name == "UT":
        V = T.permute(2, 3, 0, 1)
    elif name == "SUTS":
        V = T.permute(3, 2, 1, 0)
    else:
        raise ValueError(name)
    return V  # V[a,b,c,d] = V_{ab,cd}


def tensors(V, q):
    n = q * q
    F = torch.einsum("ajbi,AJBI->aAjJbBiI", V, V.conj()).reshape(n, n, n, n)
    delta = torch.eye(q, dtype=DT).reshape(n)
    P = torch.einsum("ajbi,i->abj", F, delta)
    E = torch.einsum("abj,j->ab", P, delta)
    R = E - torch.outer(delta, delta)
    return F, P, E, R, delta


def residuals(U, q, want=("Y", "Z", "chan")):
    """Return dict with Y_U, Y_SUS, Z_U..Z_SUTS, chan_U, chan_SUS (all tensors)."""
    out = {}
    for name in ("U", "SUS", "UT", "SUTS"):
        V = orient(U, q, name)
        F, P, E, R, delta = tensors(V, q)
        if name in ("U", "SUS"):
            X = torch.einsum("abj,cj->abc", P, R)
            if "Y" in want:
                out["Y_" + name] = torch.einsum("abj,cjd->abcd", P, X)
            if "chan" in want:
                out["chan_" + name] = torch.einsum("a,abc->bc", delta, X) / q**2
            if "X" in want:
                out["X_" + name] = X
        if "Z" in want:
            # Z_{abcdg} = sum F_{ajbi} F_{ckjl} E_{gk} P_{idm} R_{lm}
            W = torch.einsum("idm,lm->idl", P, R)          # X-like (i,d,l)
            G2 = torch.einsum("ckjl,gk->cjlg", F, E)       # (c,j,l,g)
            H = torch.einsum("cjlg,idl->cjgid", G2, W)     # (c,j,g,i,d)
            n = q * q
            # F_{ajbi} = V_{a0 j0, b0 i0} conj(V_{a1 j1, b1 i1}): contract the two copies separately
            H6 = H.reshape(n, q, q, n, q, q, n)            # c, j0, j1, g, i0, i1, d
            T = torch.einsum("AJBI,cJjgIid->ABcjgid", V, H6)
            Zt = torch.einsum("ajbi,ABcjgid->AaBbcdg", V.conj(), T)
            out["Z_" + name] = Zt.reshape(n, n, n, n, n)
    return out


def unitarity_defect(U):
    n = U.shape[0]
    return torch.linalg.norm(U.conj().T @ U - torch.eye(n, dtype=U.dtype))


def summary(U, q):
    U = torch.as_tensor(U, dtype=DT)
    r = residuals(U, q)
    s = {k: float(torch.linalg.norm(v)) for k, v in r.items()}
    s["unitarity"] = float(unitarity_defect(U))
    return s


def osr(U, q, tol=1e-9):
    """Operator Schmidt values w.r.t. site 1 | site 2."""
    T = np.asarray(U).reshape(q, q, q, q)  # a b c d
    M = T.transpose(0, 2, 1, 3).reshape(q * q, q * q)  # (a,c) x (b,d)
    s = np.linalg.svd(M, compute_uv=False)
    return s, int((s > tol * s[0]).sum())

"""Batched version of fdu.residuals: U has shape (B, n, n)."""
import torch
DT = torch.complex128


def orient(U, q, name):
    B = U.shape[0]
    T = U.reshape(B, q, q, q, q)
    return {"U": T, "SUS": T.permute(0, 2, 1, 4, 3), "UT": T.permute(0, 3, 4, 1, 2),
            "SUTS": T.permute(0, 4, 3, 2, 1)}[name]


def residuals(U, q, with_chan=True):
    B = U.shape[0]
    n = q * q
    delta = torch.eye(q, dtype=DT).reshape(n)
    res = torch.zeros(B, dtype=torch.float64)
    chans = []
    for name in ("U", "SUS", "UT", "SUTS"):
        V = orient(U, q, name)
        F = torch.einsum("zajbi,zAJBI->zaAjJbBiI", V, V.conj()).reshape(B, n, n, n, n)
        P = torch.einsum("zajbi,i->zabj", F, delta)
        E = torch.einsum("zabj,j->zab", P, delta)
        R = E - torch.outer(delta, delta)
        W = torch.einsum("zidm,zlm->zidl", P, R)       # X_{idl}
        if name in ("U", "SUS"):
            Y = torch.einsum("zabj,zcjd->zabcd", P, W)
            res = res + (Y.abs() ** 2).sum(dim=(1, 2, 3, 4))
            chans.append(torch.linalg.norm(torch.einsum("a,zabc->zbc", delta, W).reshape(B, -1), dim=1) / q ** 2)
        G2 = torch.einsum("zckjl,zgk->zcjlg", F, E)
        H = torch.einsum("zcjlg,zidl->zcjgid", G2, W)
        H6 = H.reshape(B, n, q, q, n, q, q, n)
        T = torch.einsum("zAJBI,zcJjgIid->zABcjgid", V, H6)
        Zt = torch.einsum("zajbi,zABcjgid->zAaBbcdg", V.conj(), T)
        res = res + (Zt.abs() ** 2).reshape(B, -1).sum(dim=1)
    return res, chans[0], chans[1]

"""Phase-independent necessary condition for monomial q=3 gates Diag(phi)·Perm:
the Y and Z residual components with ALL external folded legs diagonal (x0 = x1) do not depend on phi.
Classes where any such component is nonzero are excluded for every choice of phases."""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
import fdu_batch
q, n = 3, 9
classes = json.load(open("results/perm/q3_perm_classes.json"))
dg = torch.tensor([q * a + a for a in range(q)])
keep = []
for s in range(0, len(classes), 128):
    chunk = classes[s:s + 128]
    B = len(chunk)
    U = torch.zeros(B, n, n, dtype=torch.complex128)
    for k, c in enumerate(chunk):
        U[k, c["perm"], torch.arange(n)] = 1
    # recompute Y and Z, but only diagonal external components
    tot = torch.zeros(B, dtype=torch.float64)
    delta = torch.eye(q, dtype=torch.complex128).reshape(n)
    for name in ("U", "SUS", "UT", "SUTS"):
        V = fdu_batch.orient(U, q, name)
        F = torch.einsum("zajbi,zAJBI->zaAjJbBiI", V, V.conj()).reshape(B, n, n, n, n)
        P = torch.einsum("zajbi,i->zabj", F, delta)
        E = torch.einsum("zabj,j->zab", P, delta)
        R = E - torch.outer(delta, delta)
        W = torch.einsum("zidm,zlm->zidl", P, R)
        if name in ("U", "SUS"):
            Y = torch.einsum("zabj,zcjd->zabcd", P, W)
            Yd = Y[:, dg][:, :, dg][:, :, :, dg][:, :, :, :, dg]
            tot += (Yd.abs() ** 2).reshape(B, -1).sum(1)
        Z = torch.einsum("zajbi,zckjl,zgk,zidl->zabcdg", F, F, E, W)
        Zd = Z[:, dg][:, :, dg][:, :, :, dg][:, :, :, :, dg][:, :, :, :, :, dg]
        tot += (Zd.abs() ** 2).reshape(B, -1).sum(1)
    for k in range(B):
        if tot[k] < 1e-12:
            keep.append(dict(chunk[k], cls=s + k))
print("classes:", len(classes), " passing phase-independent diagonal screen:", len(keep))
json.dump(keep, open("results/perm/q3_perm_diag_pass.json", "w"))
from collections import Counter
print(Counter(k["osr"] for k in keep))

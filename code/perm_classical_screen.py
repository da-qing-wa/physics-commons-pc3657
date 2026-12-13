"""Phase-independent necessary condition for monomial q=3 gates Diag(phi)·Perm, applied to EVERY
OSR<9 permutation from code/perm_screen.py (no symmetry quotient).

The Y and Z residual components whose external folded legs are all diagonal (x0 = x1) do not depend on phi:
for a permutation gate every internal folded leg is then forced diagonal too, and each phase appears once with
V and once with conj(V). So if any such component is nonzero at phi = 0, the gate fails the FDU3 conditions for
every choice of phases. This is checked numerically below on a random sample (random phases vs phi = 0).

A permutation is excluded if (a) a channel vanishes identically (perm_screen.py), or (b) a diagonal Y/Z
component is nonzero. Any permutation not excluded is written to results/perm/q3_perm_diag_pass.json.
"""
import json, os, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, torch
import fdu_batch
from perm_screen import monomial_batch

torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
q, n = 3, 9
DT = torch.complex128
dg = torch.tensor([q * a + a for a in range(q)])     # diagonal folded index (a, a)
delta = torch.eye(q, dtype=DT).reshape(n)


def diag_screen(U):
    """Sum of |component|^2 over the Y_U, Y_SUS, Z_U, Z_SUS, Z_UT, Z_SUTS components with all external
    folded legs diagonal. Same contractions as fdu_batch.residuals / task.md, external legs restricted first."""
    B = U.shape[0]
    tot = torch.zeros(B, dtype=torch.float64)
    for name in ("U", "SUS", "UT", "SUTS"):
        V = fdu_batch.orient(U, q, name)
        F = torch.einsum("zajbi,zAJBI->zaAjJbBiI", V, V.conj()).reshape(B, n, n, n, n)
        P = torch.einsum("zajbi,i->zabj", F, delta)
        E = torch.einsum("zabj,j->zab", P, delta)
        R = E - torch.outer(delta, delta)
        W = torch.einsum("zidm,zlm->zidl", P, R)                      # X_{idl}
        if name in ("U", "SUS"):
            # Y_{abcd} = sum_j P_{abj} X_{cjd}: external legs a, b, c, d
            Yd = torch.einsum("zabj,zcjd->zabcd", P[:, dg][:, :, dg], W[:, dg][:, :, :, dg])
            tot += (Yd.abs() ** 2).reshape(B, -1).sum(1)
        # Z_{abcdg} = sum F_{ajbi} F_{ckjl} E_{gk} X_{idl}
        Fab = F[:, dg][:, :, :, dg]                                    # (a, j, b, i)
        Fc = F[:, dg]                                                  # (c, k, j, l)
        Eg = E[:, dg]                                                  # (g, k)
        G = torch.einsum("zckjl,zgk->zcjlg", Fc, Eg)
        H = torch.einsum("zcjlg,zidl->zcjgid", G, W[:, :, dg])        # external leg d
        Zd = torch.einsum("zajbi,zcjgid->zabcdg", Fab, H)
        tot += (Zd.abs() ** 2).reshape(B, -1).sum(1)
    return tot.numpy()


if __name__ == "__main__":
    d = np.load("results/perm/q3_perm_all.npz")
    perms, osr = d["perms"].astype(np.int64), d["osr"]
    both = (d["chanU"] > 1e-9) & (d["chanSUS"] > 1e-9)
    N = len(perms)

    # cross-check against the full residual code on a few gates (diagonal part <= full residual)
    Ut = monomial_batch(perms[:64], np.ones(n))
    full, _, _ = fdu_batch.residuals(Ut, q)
    assert (diag_screen(Ut) <= full.numpy() + 1e-9).all()

    # phase independence on a random sample
    rng = np.random.default_rng(7)
    idx = rng.choice(N, 2000, replace=False)
    a = diag_screen(monomial_batch(perms[idx], np.ones(n)))
    b = diag_screen(monomial_batch(perms[idx], np.exp(1j * rng.uniform(0, 2 * np.pi, (2000, n)))))
    print("phase-independence check (2000 random perms, random phases): max |diff| =", float(np.abs(a - b).max()))

    scr = np.empty(N)
    bs = 1024
    for s in range(0, N, bs):
        scr[s:s + bs] = diag_screen(monomial_batch(perms[s:s + bs], np.ones(n)))
    nz = scr > 1e-12
    print("OSR<9 permutations:", N, " both channels != 0:", int(both.sum()))
    print("diagonal Y/Z screen nonzero: all", int(nz.sum()), " among both-channel-nonzero", int((nz & both).sum()))
    print("min diagonal screen value among both-channel-nonzero:", float(scr[both].min()))
    keep = np.flatnonzero(both & ~nz)
    print("permutations NOT excluded (both channels != 0 and diagonal screen 0):", len(keep))
    print("OSR of those:", dict(Counter(osr[keep].tolist())))
    json.dump([dict(perm=perms[k].tolist(), osr=int(osr[k])) for k in keep],
              open("results/perm/q3_perm_diag_pass.json", "w"))

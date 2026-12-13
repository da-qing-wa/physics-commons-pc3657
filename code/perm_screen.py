"""Screen q=3 monomial gates Diag(phi)·Perm: OSR and channel (non)vanishing, for EVERY permutation.

No symmetry quotient is used. An earlier version reduced the 9! permutations modulo local-permutation gauge
x {U, SUS, U^T, S U^T S} and kept one representative per class. That is wrong: the checked conditions are
Y_U, Y_SUS, Z_U, Z_SUS, Z_UT, Z_SUTS, chan_U, chan_SUS. Y and chan are imposed only for U and SUS, so
U -> U^T does not map the condition set to itself, and a class representative can have a vanishing channel
while other members do not (e.g. (1,8,5,6,2,4,7,0,3)). Each permutation is now treated on its own.

Steps:
 1. OSR. With generic phases, the operator Schmidt rank of a permutation gate is the term rank of its
    realignment (9 entries, one per input). If the 9 entries sit in distinct rows and distinct columns of the
    realignment, its determinant is a single monomial, so OSR = 9 for EVERY choice of phases; App. A of
    arXiv:2606.23803 (Step 1 of the README) then forces chan_U = 0. Those permutations are excluded.
 2. Channels, for every remaining permutation, at two independent random phase draws. The entries of
    chan_U and chan_SUS are trigonometric polynomials in phi, so a channel that vanishes at a random point
    vanishes identically (with probability 1); a nonzero value at either draw means "generically nonzero".
    The two draws must agree on which channels vanish; the script stops if they do not.

Output: results/perm/q3_perm_all.npz with every OSR<9 permutation, its generic OSR and its two channel norms.
code/perm_classical_screen.py then applies the phase-independent Y/Z screen to all of them.
"""
import itertools, os, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import torch
import fdu_batch

torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
q, n = 3, 9
DT = torch.complex128


def full_term_rank(p):
    """p[cd] = ab: input (c,d) -> output (a,b). True iff the realignment entries ((a,c),(b,d)) form a
    perfect matching, i.e. OSR = 9 for all phases."""
    rows, cols = set(), set()
    for cd, ab in enumerate(p):
        c, d = divmod(cd, q); a, b = divmod(ab, q)
        rows.add((a, c)); cols.add((b, d))
    return len(rows) == n and len(cols) == n


def monomial_batch(perms, phases):
    """perms: (B, 9) int array; phases: (B, 9) complex or (9,). U[p[col], col] = phases[col]."""
    B = perms.shape[0]
    U = torch.zeros(B, n, n, dtype=DT)
    ph = torch.as_tensor(np.broadcast_to(phases, (B, n)).copy(), dtype=DT)
    U[torch.arange(B)[:, None], torch.as_tensor(perms), torch.arange(n)[None, :]] = ph
    return U


def chans(U):
    """chan_U and chan_SUS norms (task.md definition), batched."""
    B = U.shape[0]
    delta = torch.eye(q, dtype=DT).reshape(n)
    out = []
    for name in ("U", "SUS"):
        V = fdu_batch.orient(U, q, name)
        F = torch.einsum("zajbi,zAJBI->zaAjJbBiI", V, V.conj()).reshape(B, n, n, n, n)
        P = torch.einsum("zajbi,i->zabj", F, delta)
        E = torch.einsum("zabj,j->zab", P, delta)
        R = E - torch.outer(delta, delta)
        X = torch.einsum("zabj,zcj->zabc", P, R)
        out.append(torch.linalg.norm(torch.einsum("a,zabc->zbc", delta, X).reshape(B, -1), dim=1) / q ** 2)
    return out[0].numpy(), out[1].numpy()


def generic_osr(perms, phases, tol=1e-9):
    U = monomial_batch(perms, phases).reshape(-1, q, q, q, q)
    M = U.permute(0, 1, 3, 2, 4).reshape(-1, n, n)
    s = torch.linalg.svdvals(M)
    return (s > tol * s[:, :1]).sum(1).numpy()


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    ph1 = np.exp(1j * rng.uniform(0, 2 * np.pi, n))
    ph2 = np.exp(1j * rng.uniform(0, 2 * np.pi, n))
    total = 0
    cands = []
    for p in itertools.permutations(range(n)):
        total += 1
        if not full_term_rank(p):
            cands.append(p)
    perms = np.array(cands, dtype=np.int8)
    print("permutations", total, "with OSR<9 (term rank < 9):", len(perms), flush=True)

    osr = np.empty(len(perms), int)
    cU1 = np.empty(len(perms)); cS1 = np.empty(len(perms))
    cU2 = np.empty(len(perms)); cS2 = np.empty(len(perms))
    bs = 2048
    for s in range(0, len(perms), bs):
        pb = perms[s:s + bs].astype(np.int64)
        osr[s:s + bs] = generic_osr(pb, ph1)
        cU1[s:s + bs], cS1[s:s + bs] = chans(monomial_batch(pb, ph1))
        cU2[s:s + bs], cS2[s:s + bs] = chans(monomial_batch(pb, ph2))
    tol = 1e-9
    nzU1, nzS1, nzU2, nzS2 = cU1 > tol, cS1 > tol, cU2 > tol, cS2 > tol
    assert (nzU1 == nzU2).all() and (nzS1 == nzS2).all(), "phase draws disagree on channel vanishing"
    assert osr.max() < 9, "term-rank filter and numerical OSR disagree"
    both = nzU1 & nzS1
    print("OSR distribution (all OSR<9):", dict(sorted(Counter(osr.tolist()).items())))
    print("chan_U != 0:", int(nzU1.sum()), " chan_SUS != 0:", int(nzS1.sum()),
          " both != 0:", int(both.sum()), flush=True)
    print("OSR distribution (both channels != 0):", dict(sorted(Counter(osr[both].tolist()).items())))
    print("min nonzero channel norm (draw 1):", float(min(cU1[nzU1].min(), cS1[nzS1].min())),
          " max vanishing channel norm:", float(max(cU1[~nzU1].max(initial=0), cS1[~nzS1].max(initial=0),
                                                    cU2[~nzU2].max(initial=0), cS2[~nzS2].max(initial=0))))
    os.makedirs("results/perm", exist_ok=True)
    np.savez_compressed("results/perm/q3_perm_all.npz", perms=perms, osr=osr,
                        chanU=cU1, chanSUS=cS1, chanU2=cU2, chanSUS2=cS2)

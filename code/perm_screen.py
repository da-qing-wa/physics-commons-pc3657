"""Screen q=3 permutation gates (generic phases): OSR < 9 and both channels nonzero.

Then reduce by the symmetry group that maps the problem to itself:
gauge by local permutations (s⊗t) P (t^-1⊗s^-1), plus the orientation maps U->SUS, U->U^T
(these permute the set of conditions among themselves). Outputs representatives.
"""
import itertools, os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch
import fdu

q = 3
n = 9
rng = np.random.default_rng(1)
phases = np.exp(1j * rng.uniform(0, 2 * np.pi, n))


def perm_matrix(p):
    M = np.zeros((n, n), complex)
    for col, row in enumerate(p):
        M[row, col] = phases[col]
    return M


def term_rank_ok(p):
    rows = set(); cols = set()
    for cd, ab in enumerate(p):
        c, d = divmod(cd, q); a, b = divmod(ab, q)
        rows.add((a, c)); cols.add((b, d))
    return len(rows) == n and len(cols) == n   # True iff OSR = 9


def canon(p):
    """Canonical rep under local-permutation gauge and the 4 orientations (as permutations)."""
    best = None
    P = np.array(p)
    for s in itertools.permutations(range(q)):
        for t in itertools.permutations(range(q)):
            si = np.argsort(s); ti = np.argsort(t)
            for o in range(4):
                newp = [0] * n
                for cd in range(n):
                    c, d = divmod(cd, q)
                    a, b = divmod(int(P[cd]), q)
                    # orientation: U:(c,d)->(a,b); SUS:(d,c)->(b,a); UT:(a,b)->(c,d); SUTS:(b,a)->(d,c)
                    if o == 0: ic, oc = (c, d), (a, b)
                    elif o == 1: ic, oc = (d, c), (b, a)
                    elif o == 2: ic, oc = (a, b), (c, d)
                    else: ic, oc = (b, a), (d, c)
                    # gauge (s⊗t) . (t^-1⊗s^-1): input (x,y) -> (ti[x], si[y]) is mapped... apply relabel
                    x, y = ic; u, v = oc
                    x2, y2 = t[x], s[y]          # input relabel by (t⊗s)
                    u2, v2 = s[u], t[v]          # output relabel by (s⊗t)
                    newp[q * x2 + y2] = q * u2 + v2
                tp = tuple(newp)
                if best is None or tp < best:
                    best = tp
    return best


if __name__ == "__main__":
    cands = []
    total = 0
    for p in itertools.permutations(range(n)):
        total += 1
        if term_rank_ok(p):
            continue
        cands.append(p)
    print("permutations", total, "with OSR<9:", len(cands), flush=True)
    reps = {}
    for p in cands:
        c = canon(p)
        reps.setdefault(c, 0)
        reps[c] += 1
    print("classes under gauge-perm x orientations:", len(reps), flush=True)
    good = []
    for c in reps:
        U = perm_matrix(c)
        r = fdu.residuals(torch.tensor(U), q, want=("chan",))
        cu, cs = float(torch.linalg.norm(r["chan_U"])), float(torch.linalg.norm(r["chan_SUS"]))
        _, osr = fdu.osr(U, q)
        if cu > 1e-9 and cs > 1e-9:
            good.append(dict(perm=list(c), osr=osr, chanU=cu, chanSUS=cs, mult=reps[c]))
    print("classes with both channels nonzero:", len(good))
    os.makedirs("results/perm", exist_ok=True)
    json.dump(good, open("results/perm/q3_perm_classes.json", "w"))
    from collections import Counter
    print("OSR distribution among good:", Counter(g["osr"] for g in good))

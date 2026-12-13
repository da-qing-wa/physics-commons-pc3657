"""Diagnostic only (nothing here is used for exclusion): how the old symmetry quotient of perm_screen.py
(local-permutation gauge x {U, SUS, U^T, S U^T S}, removed in the corrected version) misclassified permutations.

Reads results/perm/q3_perm_all.npz (perm_screen.py). For each OSR<9 permutation it computes the old canonical
class representative and reports how many permutations with both channels nonzero sat in a class whose
representative had a vanishing channel, and so were never passed to the Y/Z screen. For comparison it also
reports whether the channel verdict is constant on the smaller orbits that drop the transpose
(gauge x {U, SUS}). That is an empirical observation, not a proof, and the screen does not rely on it.
"""
import itertools
import numpy as np

q, n = 3, 9


def group_maps(orients):
    """For each (s, t, orientation), the maps f (inputs) and g (outputs) with newp[f[cd]] = g[p[cd]],
    exactly as in the old canon() (old orientation o=0: U, 1: SUS, 2: U^T, 3: S U^T S)."""
    maps = []
    for s in itertools.permutations(range(q)):
        for t in itertools.permutations(range(q)):
            for o in orients:
                if o in (0, 1):
                    f = np.empty(n, int); g = np.empty(n, int)
                    for c in range(q):
                        for d in range(q):
                            ic = (c, d) if o == 0 else (d, c)
                            f[q * c + d] = q * t[ic[0]] + s[ic[1]]
                            oc = (c, d) if o == 0 else (d, c)
                            g[q * c + d] = q * s[oc[0]] + t[oc[1]]
                    maps.append(("io", f, g))
                else:   # transpose: inputs and outputs swap roles; newp[f[p[cd]]] = g[cd]
                    f = np.empty(n, int); g = np.empty(n, int)
                    for a in range(q):
                        for b in range(q):
                            ic = (a, b) if o == 2 else (b, a)
                            f[q * a + b] = q * t[ic[0]] + s[ic[1]]
                            g[q * a + b] = q * s[ic[0]] + t[ic[1]]
                    maps.append(("T", f, g))
    return maps


def canon_all(perms, maps):
    N = len(perms)
    best = np.full_like(perms, n)          # larger than any entry: first map always wins
    rows = np.arange(N)[:, None]
    for kind, f, g in maps:
        newp = np.empty_like(perms)
        if kind == "io":
            newp[rows, f[None, :]] = g[perms]
        else:
            newp[rows, f[perms]] = g[None, :]
        # lexicographic min, row by row
        diff = newp != best
        first = diff.argmax(1)
        smaller = diff.any(1) & (newp[np.arange(N), first] < best[np.arange(N), first])
        best = np.where(smaller[:, None], newp, best)
    return best


def key(a):
    return a @ (n ** np.arange(n - 1, -1, -1))


if __name__ == "__main__":
    d = np.load("results/perm/q3_perm_all.npz")
    perms = d["perms"].astype(np.int64)
    both = (d["chanU"] > 1e-9) & (d["chanSUS"] > 1e-9)
    pos = {k: i for i, k in enumerate(key(perms).tolist())}

    for label, orients in (("old: gauge x {U,SUS,UT,SUTS}", (0, 1, 2, 3)), ("gauge x {U,SUS}", (0, 1))):
        reps = canon_all(perms, group_maps(orients))
        rk = key(reps)
        rep_both = np.array([both[pos[k]] for k in rk.tolist()])
        classes = np.unique(rk)
        nonconst = len(np.unique(rk[both])) + len(np.unique(rk[~both])) - len(classes)
        print(f"{label}: {len(classes)} classes; reps with both channels != 0: "
              f"{sum(both[pos[k]] for k in classes.tolist())}; classes with mixed channel verdict: {nonconst}; "
              f"perms with both channels != 0 whose rep has a vanishing channel: {int((both & ~rep_both).sum())}")
    ex = np.array([1, 8, 5, 6, 2, 4, 7, 0, 3])
    i = pos[int(key(ex[None])[0])]
    r = canon_all(ex[None], group_maps((0, 1, 2, 3)))[0]
    print("example", ex.tolist(), "both channels != 0:", bool(both[i]), "; old rep", r.tolist(),
          "both channels != 0:", bool(both[pos[int(key(r[None])[0])]]))

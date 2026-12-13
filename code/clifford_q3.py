"""Exhaustive search over the two-qutrit Clifford group (mod phases) for nontrivial FDU3 gates.

Every two-qutrit Clifford is U_S · P with S in Sp(4, F_3) (51840 elements) and P one of 81 two-qutrit Paulis.
OSR and the (non)vanishing of both two-layer channels do not depend on P (Λ's right input is maximally
mixed and a left-input Pauli only conjugates the input), so we filter at the level of S, then check all
81 Pauli dressings of the survivors with the full FDU3 residual.
"""
import itertools, json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch
import fdu, fdu_batch

q, n = 3, 9
w = np.exp(2j * np.pi / 3)
X = np.roll(np.eye(3), 1, axis=0)          # X|a> = |a+1>
Zp = np.diag([1, w, w * w])
I3 = np.eye(3)


def pauli1(x, z):
    return np.linalg.matrix_power(X, x % 3) @ np.linalg.matrix_power(Zp, z % 3)


def pauli(v):  # v = (x1,z1,x2,z2)
    return np.kron(pauli1(v[0], v[1]), pauli1(v[2], v[3]))


ALLV = list(itertools.product(range(3), repeat=4))
PAULIS = np.array([pauli(v) for v in ALLV])          # (81,9,9)


def symplectic_of(U):
    """Columns: images of basis Paulis X1,Z1,X2,Z2 under conjugation U P U^dag."""
    S = np.zeros((4, 4), dtype=int)
    for col, e in enumerate(np.eye(4, dtype=int)):
        Pc = U @ pauli(e) @ U.conj().T
        ov = np.abs(np.einsum("kij,ij->k", PAULIS.conj(), Pc)) / 9
        k = int(np.argmax(ov))
        assert abs(ov[k] - 1) < 1e-9, ov[k]
        S[:, col] = ALLV[k]
    return S


F = np.array([[w ** (i * j) for j in range(3)] for i in range(3)]) / np.sqrt(3)
Sg = np.diag([1, 1, w])
CSUM = np.zeros((9, 9))
for a in range(3):
    for b in range(3):
        CSUM[3 * a + (a + b) % 3, 3 * a + b] = 1
gens = [np.kron(F, I3), np.kron(I3, F), np.kron(Sg, I3), np.kron(I3, Sg), CSUM]
gS = [symplectic_of(g) for g in gens]


def key(S):
    return S.tobytes()


def bfs():
    seen = {key(np.eye(4, dtype=int)): np.eye(9, dtype=complex)}
    frontier = [(np.eye(4, dtype=int), np.eye(9, dtype=complex))]
    while frontier:
        new = []
        for S, U in frontier:
            for G, GS in zip(gens, gS):
                S2 = (GS @ S) % 3
                k = key(S2)
                if k not in seen:
                    U2 = G @ U
                    seen[k] = U2
                    new.append((S2, U2))
        frontier = new
    return seen


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    t = time.time()
    group = bfs()
    print("symplectic group size", len(group), "time", round(time.time() - t, 1), flush=True)
    # spot-check the stored unitaries realise their symplectic matrices
    for k in list(group)[:50]:
        assert key(symplectic_of(group[k])) == k
    stats = {"osr": {}, "both_chan": 0}
    survivors = []
    for k, U in group.items():
        _, r = fdu.osr(U, q, tol=1e-8)
        stats["osr"][r] = stats["osr"].get(r, 0) + 1
        if r >= 9:
            continue
        ch = fdu.residuals(torch.tensor(U), q, want=("chan",))
        cu, cs = float(torch.linalg.norm(ch["chan_U"])), float(torch.linalg.norm(ch["chan_SUS"]))
        if cu > 1e-9 and cs > 1e-9:
            survivors.append(U)
    print("OSR distribution over Sp(4,3) reps:", stats["osr"], flush=True)
    print("symplectic classes with OSR<9 and both channels nonzero:", len(survivors), flush=True)
    # full check with 81 Pauli dressings
    best = []
    nzero = 0
    allU = [U @ P for U in survivors for P in PAULIS]
    for s in range(0, len(allU), 256):
        Ub = torch.tensor(np.array(allU[s:s + 256]))
        res, cu, cs = fdu_batch.residuals(Ub, q)
        for i in range(len(Ub)):
            r = float(res[i])
            if r < 1e-9:
                nzero += 1
            best.append(r)
        if s % (256 * 20) == 0:
            print(" checked", s + len(Ub), "of", len(allU), "min res so far", min(best), flush=True)
    best = np.array(best)
    print("total dressed gates checked:", len(best), " with FDU3 residual < 1e-9:", nzero,
          " min residual:", best.min() if len(best) else None)
    vals, cnt = np.unique(np.round(best, 6), return_counts=True)
    print("smallest residual values (value: count):", list(zip(vals[:8].tolist(), cnt[:8].tolist())))
    os.makedirs("results/clifford", exist_ok=True)
    json.dump(dict(group=len(group), osr=stats["osr"], survivors=len(survivors), checked=len(best),
                   zero=nzero, min=float(best.min()) if len(best) else None),
              open("results/clifford/q3_summary.json", "w"))

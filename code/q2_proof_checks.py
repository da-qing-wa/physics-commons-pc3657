"""Numerical/symbolic checks of the steps of the q=2 no-go argument.

(1) checker channel  (1/q^2) sum_a delta_a X_{abc}  ==  Psi∘Lambda - depol  (physical definition)
(2) KAK core exp(i(c1 XX + c2 YY + c3 ZZ)) = sum_k lam_k sigma_k⊗sigma_k with the stated lam_k,
    and casework: OSR<=2  =>  at most one angle is "generic" (neither sin nor cos zero).
(3) For OSR-2 qubit gates Lambda is completely depolarizing (random samples).
(4) App. A step: if the realignment of V is invertible then Z_V=0 forces X_V=0 (check that the
    linear map (a,b)->(j,i) given by F is D⊗conj(D) with D the realignment).
"""
import itertools, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import sympy as sp
from scipy.stats import unitary_group
from scipy.linalg import expm
import torch
import fdu

rng = np.random.default_rng(0)
I2 = np.eye(2); X = np.array([[0, 1], [1, 0]]); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1])


def ptrace(rho, dims, keep):
    n = len(dims)
    r = rho.reshape(dims + dims)
    idx = list(range(n))
    for k in sorted([i for i in range(n) if i not in keep], reverse=True):
        r = np.trace(r, axis1=k, axis2=k + r.ndim // 2)
    d = int(np.prod([dims[i] for i in keep]))
    return r.reshape(d, d)


def phys_channel(U, q):
    """Matrix of A -> tr_{0,2}[U12 U01 (A⊗I/q⊗I/q) U01^† U12^†] - tr(A) I/q, in folded basis."""
    Iq = np.eye(q)
    U01 = np.kron(U, Iq); U12 = np.kron(Iq, U)
    W = U12 @ U01
    M = np.zeros((q * q, q * q), complex)
    for b0 in range(q):
        for b1 in range(q):
            A = np.zeros((q, q)); A[b0, b1] = 1
            rho = np.kron(np.kron(A, Iq / q), Iq / q)
            out = ptrace(W @ rho @ W.conj().T, [q, q, q], [1]) - np.trace(A) * Iq / q
            M[:, q * b0 + b1] = out.reshape(-1)
    return M


def check1():
    for q in (2, 3):
        U = unitary_group.rvs(q * q, random_state=5)
        r = fdu.residuals(torch.tensor(U), q, want=("chan",))
        C = r["chan_U"].numpy()   # indices (b, c): from leg b to leg c
        Mp = phys_channel(U, q)   # (c, b)
        # The folded leg (c0,c1) of the checker corresponds to ket c0, bra c1 of the output.
        d = min(np.linalg.norm(C.T - Mp), np.linalg.norm(C - Mp), np.linalg.norm(C.T - Mp.conj()))
        print(f"(1) q={q}: |checker chan| = {np.linalg.norm(C):.6f}, |phys| = {np.linalg.norm(Mp):.6f}, best match diff = {d:.2e}")


def check2():
    c1, c2, c3 = sp.symbols("c1 c2 c3", real=True)
    P = [sp.eye(2), sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])]
    kron = lambda A, B: sp.kronecker_product(A, B)
    core = sp.eye(4)
    for ang, k in ((c1, 1), (c2, 2), (c3, 3)):
        core = core * (sp.cos(ang) * sp.eye(4) + sp.I * sp.sin(ang) * kron(P[k], P[k]))
    C, S = [sp.cos(c) for c in (c1, c2, c3)], [sp.sin(c) for c in (c1, c2, c3)]
    lam = [C[0]*C[1]*C[2] + sp.I*S[0]*S[1]*S[2], C[0]*S[1]*S[2] + sp.I*S[0]*C[1]*C[2],
           S[0]*C[1]*S[2] + sp.I*C[0]*S[1]*C[2], S[0]*S[1]*C[2] + sp.I*C[0]*C[1]*S[2]]
    # the exp(i c XX) etc commute, so core = prod; compare up to sign per Pauli term
    ok = True
    for k in range(4):
        coef = sp.simplify((core * kron(P[k], P[k]).H).trace() / 4)
        ok &= sp.simplify(sp.expand(coef**2 - lam[k]**2)) == 0
    print("(2) lambda_k formula (up to sign):", ok)
    # casework: each angle state 'C' (cos=0), 'S' (sin=0), 'N' (neither)
    bad = []
    for st in itertools.product("CSN", repeat=3):
        cz = [s == "C" for s in st]; sz = [s == "S" for s in st]
        def zero(re_idx, im_idx):
            # re part = prod of factors; zero if any factor zero
            f = lambda pat: any((cz[i] if pat[i] == "c" else sz[i]) for i in range(3))
            return f(re_idx) and f(im_idx)
        pats = [("ccc", "sss"), ("css", "scc"), ("scs", "csc"), ("ssc", "ccs")]
        nz = sum(1 for p in pats if not zero(*p))
        if nz <= 2 and sum(s == "N" for s in st) >= 2:
            bad.append(st)
        if nz == 3:
            bad.append(("rank3",) + st)
    print("(2) casework violations (OSR<=2 with >=2 generic angles, or OSR=3):", bad)


def check3():
    worst = 0
    for t in range(200):
        a, b, c, d = (unitary_group.rvs(2, random_state=rng.integers(1 << 30)) for _ in range(4))
        th = rng.uniform(0, np.pi)
        U = np.kron(a, b) @ expm(1j * th * np.kron(Z, Z)) @ np.kron(c, d)
        # Lambda(A) = tr_0[U (A⊗I/2) U^†] - tr(A) I/2
        for b0 in range(2):
            for b1 in range(2):
                A = np.zeros((2, 2)); A[b0, b1] = 1
                out = ptrace(U @ np.kron(A, I2 / 2) @ U.conj().T, [2, 2], [1]) - np.trace(A) * I2 / 2
                worst = max(worst, np.abs(out).max())
        s, r = fdu.osr(U, 2)
        assert r == 2, r
        ch = fdu.residuals(torch.tensor(U), 2, want=("chan",))
        worst = max(worst, float(torch.linalg.norm(ch["chan_U"])), float(torch.linalg.norm(ch["chan_SUS"])))
    print("(3) OSR-2 qubit gates: max |Lambda - depol|, |chan| over 200 samples:", f"{worst:.2e}")


def check4():
    q = 3
    U = unitary_group.rvs(9, random_state=7)
    V = torch.tensor(U).reshape(q, q, q, q)
    F, *_ = fdu.tensors(V, q)
    n = q * q
    Fm = F.permute(0, 2, 1, 3).reshape(n * n, n * n).numpy()   # rows (a,b), cols (j,i)
    D = U.reshape(q, q, q, q).transpose(0, 2, 1, 3).reshape(n, n)  # rows (a0,b0), cols (j0,i0)
    K = np.kron(D, D.conj()).reshape(q, q, q, q, q, q, q, q)      # (a0,b0,a1,b1),(j0,i0,j1,i1)
    K = K.transpose(0, 2, 1, 3, 4, 6, 5, 7).reshape(n * n, n * n)
    print("(4) folded dual == D⊗conj(D) (reindexed):", np.allclose(Fm, K),
          "; rank(D) = OSR =", np.linalg.matrix_rank(D))


if __name__ == "__main__":
    check1(); check2(); check3(); check4()

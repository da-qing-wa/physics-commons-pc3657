"""Tangent space of the FDU3 variety at C1 (q=4) and a first-order test of conjecture (H):
do non-gauge tangent directions keep Λ_V, Ψ_V partial isometries (singular values in {0,1}) to first order?

U(p) = C1 · expm(i H(p)),  p in R^256.  J = d residual / dp at p=0 on a fixed random subsample of rows.
"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch
from torch.func import jvp
import fdu, search
from validate_record import grab

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
DT = fdu.DT
q, n = 4, 16
C1 = torch.tensor(grab("eq:FDU3_cliff_rank_4") / 2, dtype=DT)
NP = n * n
NROWS = int(sys.argv[1]) if (__name__ == "__main__" and len(sys.argv) > 1) else 300000
g = torch.Generator().manual_seed(0)
nfull = 2 * (2 * q ** 8 + 4 * q ** 10)
rows = torch.randperm(nfull, generator=g)[:NROWS]


def U_of(p):
    return C1 @ search.su_from(p, n)


def resvec(p):
    r = fdu.residuals(U_of(p), q, want=("Y", "Z"))
    v = torch.cat([r[k].reshape(-1) for k in ("Y_U", "Y_SUS", "Z_U", "Z_SUS", "Z_UT", "Z_SUTS")])
    return torch.cat([v.real, v.imag])[rows]


def ptrace_out(Ufull, keep_right):
    """Matrices (folded, q^2 x q^2) of Λ (keep right output) or Ψ (keep left output), input on left site."""
    I = torch.eye(q, dtype=DT)
    cols = []
    for b0 in range(q):
        for b1 in range(q):
            A = torch.zeros(q, q, dtype=DT); A[b0, b1] = 1
            out = (Ufull @ torch.kron(A, I / q) @ Ufull.conj().T).reshape(q, q, q, q)
            red = torch.einsum("abcb->ac", out) if not keep_right else torch.einsum("abad->bd", out)
            cols.append(red.reshape(-1))
    return torch.stack(cols, dim=1)


def channels(p):
    U = U_of(p)
    out = []
    for o in ("U", "SUS"):
        V = fdu.orient(U, q, o).reshape(n, n)
        out += [ptrace_out(V, True), ptrace_out(V, False)]
    return torch.stack(out)       # [Λ_U, Ψ_U, Λ_SUS, Ψ_SUS]


def p_of_H(H):
    iu = torch.triu_indices(n, n, 1)
    up = H[iu[0], iu[1]]
    return torch.cat([up.real, up.imag, torch.diagonal(H).real])


if __name__ == "__main__":
    t = time.time()
    p0 = torch.zeros(NP, dtype=torch.float64)
    r0 = resvec(p0)
    print("residual at C1 (sampled):", float(r0.norm()), flush=True)
    J = torch.zeros(NROWS, NP, dtype=torch.float64)
    for k in range(NP):
        e = torch.zeros(NP, dtype=torch.float64); e[k] = 1
        J[:, k] = jvp(resvec, (p0,), (e,))[1]
        if k % 64 == 0:
            print(" jvp", k, round(time.time() - t, 1), flush=True)
    s = torch.linalg.svdvals(J)
    print("smallest 80 singular values of J:\n", np.array2string(s.numpy()[-80:], precision=3), flush=True)
    U_, S_, Vh = torch.linalg.svd(J, full_matrices=False)
    # gauge + phase directions
    G = []
    I4 = torch.eye(q, dtype=DT)
    basis_h = []
    for i in range(q):
        for j in range(q):
            h = torch.zeros(q, q, dtype=DT)
            if i == j: h[i, i] = 1
            elif i < j: h[i, j] = 1; h[j, i] = 1
            else: h[i, j] = 1j; h[j, i] = -1j
            basis_h.append(h)
    for h in basis_h:
        for side in (0, 1):
            hl = torch.kron(h, I4) if side == 0 else torch.kron(I4, h)
            hr = torch.kron(I4, h) if side == 0 else torch.kron(h, I4)
            H = C1.conj().T @ hl @ C1 - hr
            G.append(p_of_H(H))
    G.append(p_of_H(torch.eye(n, dtype=DT)))
    G = torch.stack(G, 1)
    Gq, Gr = torch.linalg.qr(G)
    gs = torch.linalg.svdvals(G)
    gdim = int((gs > 1e-9 * gs[0]).sum())
    print("gauge+phase span dim:", gdim, " |J·gauge| max:", float((J @ G).norm(dim=0).max()), flush=True)
    for tol in (1e-6, 1e-5, 1e-4, 1e-3):
        null = int((S_ < tol * S_[0]).sum())
        print(f"tol {tol:g}: numerical null-space dim {null}  (non-gauge ≈ {null - gdim})", flush=True)
    json.dump(dict(sv=S_.tolist(), gdim=gdim), open("results/tangent_c1_sv.json", "w"))
    # choose null space by the largest relative gap in the tail
    tail = S_.numpy()
    ratios = tail[1:] / tail[:-1]
    k_gap = int(np.argmin(ratios[100:])) + 100 + 1   # search the gap after the first 100 values
    print("gap at index", k_gap, "values", tail[k_gap - 1], tail[k_gap], flush=True)
    N = Vh[k_gap:].T                                  # null-space basis (NP x d)
    # remove gauge
    Gb = torch.linalg.qr(G)[0][:, :gdim]
    Nperp = N - Gb @ (Gb.T @ N)
    Uq, Sq, _ = torch.linalg.svd(Nperp, full_matrices=False)
    Nng = Uq[:, Sq > 1e-6]
    print("non-gauge tangent directions:", Nng.shape[1], flush=True)
    # first-order test of (H)
    C0 = channels(p0)
    names = ["Λ_U", "Ψ_U", "Λ_SUS", "Ψ_SUS"]
    lin = {nm: [] for nm in names}
    for k in range(Nng.shape[1]):
        d = jvp(channels, (p0,), (Nng[:, k].clone(),))[1]
        for c, nm in enumerate(names):
            W, S0, Vh0 = torch.linalg.svd(C0[c])
            one = S0 > 0.5
            Wo, Wz = W[:, one], W[:, ~one]
            Vo, Vz = Vh0.conj().T[:, one], Vh0.conj().T[:, ~one]
            A = Wz.conj().T @ d[c] @ Vz                       # creates new nonzero singular values
            B = Wo.conj().T @ d[c] @ Vo
            Bs = (B + B.conj().T) / 2                         # moves singular values at 1
            lin[nm].append(torch.cat([A.reshape(-1), Bs.reshape(-1)]))
    for nm in names:
        M = torch.stack(lin[nm], 1) if lin[nm] else torch.zeros(1, 1)
        sv = torch.linalg.svdvals(M) if M.numel() > 1 else torch.zeros(1)
        print(f"{nm}: largest first-order violation singular values over non-gauge tangent space:",
              np.array2string(sv.numpy()[:6], precision=3), flush=True)
    print("time", round(time.time() - t, 1))

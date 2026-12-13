"""Multi-start minimisation of the FDU3 residual with a penalty keeping both channel differences nonzero.

loss = sum_V ||Y_V||^2 + sum_V ||Z_V||^2 + w * sum_{V=U,SUS} relu(c - ||chan_V||)^2
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch
import fdu

DT = fdu.DT
PAULI = [torch.tensor(m, dtype=DT) for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]


def su_from(params, q):
    """Unitary from q^2 real params via expm(i H)."""
    H = torch.zeros(q, q, dtype=DT)
    iu = torch.triu_indices(q, q, 1)
    k = q * (q - 1) // 2
    H = H.index_put((iu[0], iu[1]), torch.complex(params[:k], params[k:2 * k]))
    H = H + H.conj().T
    H = H + torch.diag(params[2 * k:2 * k + q].to(DT))
    return torch.linalg.matrix_exp(1j * H)


class Param:
    def __init__(self, kind, q, rank=None):
        self.kind, self.q, self.rank = kind, q, rank
        n = q * q
        if kind == "full":
            self.size = n * n
        elif kind == "osr2q2":      # (u1⊗u2) exp(iθ ZZ) (v1⊗v2)
            assert q == 2
            self.size = 4 * 4 + 1
        elif kind == "near":        # (u1⊗u2) U0 (v1⊗v2) expm(iH), U0 from file NEAR_U0
            self.U0 = torch.tensor(np.load(NEAR_U0), dtype=DT)
            self.size = 4 * q * q + n * n
        elif kind == "bitswap":     # (u1⊗u2) S [P1⊗W1 + G6 on span{|1>,|2>}⊗C^q] (v1⊗v2)
            assert q == 3
            self.size = 4 * 9 + 9 + 36
        elif kind == "zeroblock":   # U_{(a,0),(b,0)} = 0: (A1⊕A2)(I⊗X01)(B1⊕B2)  (rank-1 kernel of realignment)
            m = n - q
            self.size = 2 * (q * q + m * m)
            r0 = [q * a for a in range(q)]
            self.perm = torch.tensor(r0 + [i for i in range(n) if i not in r0])
            X01 = torch.eye(q, dtype=DT)[[1, 0] + list(range(2, q))]
            self.M0 = torch.kron(torch.eye(q, dtype=DT), X01)
        elif kind == "ctrl":        # (u1⊗u2) [sum_a |a><a| ⊗ W_a] (v1⊗v2)   OSR <= q
            self.size = 4 * q * q + q * q * q
        elif kind == "ctrlswap":    # (u1⊗u2) S [sum_a |a><a| ⊗ W_a] (v1⊗v2)
            self.size = 4 * q * q + q * q * q
        else:
            raise ValueError(kind)

    def build(self, x):
        q, n = self.q, self.q * self.q
        if self.kind == "full":
            return su_from(x, n)
        if self.kind == "near":
            m = q * q
            u = [su_from(x[m * i:m * i + m], q) for i in range(4)]
            return torch.kron(u[0], u[1]) @ self.U0 @ torch.kron(u[2], u[3]) @ su_from(x[4 * m:], n)
        if self.kind == "bitswap":
            u = [su_from(x[9 * i:9 * i + 9], 3) for i in range(4)]
            W1 = su_from(x[36:45], 3)
            G6 = su_from(x[45:81], 6)
            C = torch.zeros(9, 9, dtype=DT)
            C[0:3, 0:3] = W1                    # |0>⊗C^3 block (indices 0..2)
            C[3:9, 3:9] = G6                    # |1>,|2> ⊗ C^3 block (indices 3..8)
            S = torch.zeros(9, 9, dtype=DT)
            for a in range(3):
                for b in range(3):
                    S[3 * b + a, 3 * a + b] = 1
            return torch.kron(u[0], u[1]) @ S @ C @ torch.kron(u[2], u[3])
        if self.kind == "zeroblock":
            m = n - q
            o = 0
            blocks = []
            for _ in range(2):
                A1 = su_from(x[o:o + q * q], q); o += q * q
                A2 = su_from(x[o:o + m * m], m); o += m * m
                Bd = torch.zeros(n, n, dtype=DT)
                Bd[:q, :q] = A1; Bd[q:, q:] = A2
                P = torch.eye(n, dtype=DT)[self.perm]          # P maps natural basis -> block order
                blocks.append(P.T @ Bd @ P)
            return blocks[0] @ self.M0 @ blocks[1]
        if self.kind == "osr2q2":
            u = [su_from(x[4 * i:4 * i + 4], 2) for i in range(4)]
            th = x[16]
            ZZ = torch.kron(PAULI[2], PAULI[2])
            C = torch.linalg.matrix_exp(1j * th.to(DT) * ZZ)
            return torch.kron(u[0], u[1]) @ C @ torch.kron(u[2], u[3])
        if self.kind in ("ctrl", "ctrlswap"):
            m = q * q
            u = [su_from(x[m * i:m * i + m], q) for i in range(4)]
            Ws = [su_from(x[4 * m + m * a:4 * m + m * a + m], q) for a in range(q)]
            C = torch.zeros(n, n, dtype=DT)
            for a in range(q):
                Pa = torch.zeros(q, q, dtype=DT); Pa[a, a] = 1
                C = C + torch.kron(Pa, Ws[a])
            if self.kind == "ctrlswap":
                S = torch.zeros(n, n, dtype=DT)
                for a in range(q):
                    for b in range(q):
                        S[q * b + a, q * a + b] = 1
                C = S @ C
            return torch.kron(u[0], u[1]) @ C @ torch.kron(u[2], u[3])


PEN = "chan"
HOPS = 0
HOPSCALE = 0.1
OBJ = "pen"
ALPHA = 1.0
NEAR_U0 = None
HSCALE = None     # for kind "near": init scale of the H block (local params use --scale)
OSR_R = None      # if set, penalise operator-Schmidt values beyond the first OSR_R
OSR_W = 0.0


def osr_tail(U, q):
    D = U.reshape(q, q, q, q).permute(0, 2, 1, 3).reshape(q * q, q * q)
    s = torch.linalg.svdvals(D)
    return (s[OSR_R:] ** 2).sum()


def loss_fn(U, q, w, c):
    r = fdu.residuals(U, q, want=("Y", "Z", "chan", "X"))
    res = sum((v.abs() ** 2).sum() for k, v in r.items() if k[0] in "YZ")
    if PEN == "chan":
        ch = [torch.linalg.norm(r["chan_U"]), torch.linalg.norm(r["chan_SUS"])]
    else:  # "X": only require the gate not to be DU2 (max of the two X norms)
        nx = torch.sqrt(torch.linalg.norm(r["X_U"]) ** 2 + torch.linalg.norm(r["X_SUS"]) ** 2)
        ch = [nx, nx]
    if OBJ == "ratio":   # scale-free: log res - ALPHA * sum log chan
        L = torch.log(res + 1e-300) - ALPHA * sum(torch.log(x + 1e-300) for x in ch)
    else:
        pen = sum(torch.relu(c - x) ** 2 for x in ch)
        L = res + w * pen
    if OSR_R is not None:
        L = L + OSR_W * osr_tail(U, q)
    return L, res, ch


def run(kind, q, seeds, w, c, iters, out, scale):
    par = Param(kind, q)
    rows = []
    for s in seeds:
        g = torch.Generator().manual_seed(s)
        x = scale * torch.randn(par.size, generator=g, dtype=torch.float64)
        if kind == "near" and HSCALE is not None:
            x[4 * q * q:] *= HSCALE / scale
        x = x.requires_grad_()
        opt = torch.optim.LBFGS([x], lr=1, max_iter=iters, tolerance_grad=1e-14,
                                tolerance_change=1e-16, history_size=50, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            L, _, _ = loss_fn(par.build(x), q, w, c)
            L.backward()
            return L

        t = time.time()
        try:
            opt.step(closure)
        except Exception as e:
            print("seed", s, "error", e)
            continue
        with torch.no_grad():
            U = par.build(x)
            L, res, ch = loss_fn(U, q, w, c)
        # basin hopping
        for h in range(HOPS):
            x0 = x.detach().clone(); L0 = float(L)
            with torch.no_grad():
                x.add_(HOPSCALE * torch.randn(par.size, generator=g, dtype=torch.float64))
            opt = torch.optim.LBFGS([x], lr=1, max_iter=iters, tolerance_grad=1e-14,
                                    tolerance_change=1e-16, history_size=50, line_search_fn="strong_wolfe")
            try:
                opt.step(closure)
            except Exception:
                pass
            with torch.no_grad():
                L1, res1, ch1 = loss_fn(par.build(x), q, w, c)
                if not float(L1) < L0:
                    x.copy_(x0)
                else:
                    L, res, ch = L1, res1, ch1
            if float(res) < 1e-20:
                break
        with torch.no_grad():
            U = par.build(x)
        row = dict(seed=s, loss=float(L), res=float(res), chanU=float(ch[0]), chanSUS=float(ch[1]),
                   time=round(time.time() - t, 1))
        rows.append(row)
        print(json.dumps(row), flush=True)
        if out:
            np.save(os.path.join(out, f"{kind}_q{q}_s{s}.npy"), U.numpy())
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="full")
    ap.add_argument("--q", type=int, default=2)
    ap.add_argument("--seeds", default="0:10")
    ap.add_argument("--w", type=float, default=10.0)
    ap.add_argument("--c", type=float, default=0.1)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--pen", default="chan")
    ap.add_argument("--osr", type=int, default=-1)
    ap.add_argument("--osrw", type=float, default=10.0)
    ap.add_argument("--u0", default="")
    ap.add_argument("--hscale", type=float, default=0.05)
    ap.add_argument("--obj", default="pen")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--hops", type=int, default=0)
    ap.add_argument("--hopscale", type=float, default=0.1)
    a = ap.parse_args()
    HOPS, HOPSCALE = a.hops, a.hopscale
    OBJ, ALPHA = a.obj, a.alpha
    PEN = a.pen
    NEAR_U0, HSCALE = a.u0, a.hscale
    if a.osr >= 0:
        OSR_R, OSR_W = a.osr, a.osrw
    lo, hi = map(int, a.seeds.split(":"))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    rows = run(a.kind, a.q, range(lo, hi), a.w, a.c, a.iters, a.out, a.scale)
    rs = sorted(r["res"] for r in rows)
    print("SUMMARY", a.kind, "q", a.q, "n", len(rows), "min res", rs[:5])

"""Direct numerical test of conjecture (H) near C1 (q=4).

Minimise  res_FDU3(U) + w * relu(delta - dist01)^2  over U = C1 · expm(iH),
where dist01 = sqrt( sum over singular values s of Λ_U, Ψ_U, Λ_SUS, Ψ_SUS of min(s, 1-s)^2 ).
If (H) holds on the FDU3 variety near C1, min res stays > 0 and grows with delta.
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
import fdu, search
from tangent_c1 import ptrace_out, C1
CORE = os.environ.get("CORE")
if CORE:
    C1 = torch.tensor(np.load(CORE), dtype=torch.complex128)

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
q, n = 4, 16
DT = fdu.DT


def dist01(U):
    tot = 0
    for o in ("U", "SUS"):
        V = fdu.orient(U, q, o).reshape(n, n)
        for keep in (True, False):
            s = torch.linalg.svdvals(ptrace_out(V, keep))
            tot = tot + (torch.minimum(s, 1 - s) ** 2).sum()
    return torch.sqrt(tot + 1e-30)


def run(delta, seed, iters=600, w=1e4, eps=0.01):
    g = torch.Generator().manual_seed(seed)
    x = (eps * torch.randn(n * n, generator=g, dtype=torch.float64)).requires_grad_()
    opt = torch.optim.LBFGS([x], lr=1, max_iter=iters, tolerance_grad=1e-15, tolerance_change=1e-18,
                            history_size=50, line_search_fn="strong_wolfe")

    def parts():
        U = C1 @ search.su_from(x, n)
        r = fdu.residuals(U, q)
        res = sum((v.abs() ** 2).sum() for k, v in r.items() if k[0] in "YZ")
        ch = min(float(torch.linalg.norm(r["chan_U"])), float(torch.linalg.norm(r["chan_SUS"])))
        return U, res, dist01(U), ch

    def cl():
        opt.zero_grad()
        _, res, d, _ = parts()
        L = res + w * torch.relu(delta - d) ** 2
        L.backward()
        return L
    t = time.time()
    opt.step(cl)
    with torch.no_grad():
        U, res, d, ch = parts()
    os.makedirs("results/conjH", exist_ok=True)
    np.save(f"results/conjH/d{delta}_s{seed}.npy", U.detach().numpy())
    return dict(delta=delta, seed=seed, res=float(res), dist01=float(d), minchan=ch, time=round(time.time() - t, 1))


if __name__ == "__main__":
    for delta in [float(v) for v in sys.argv[1].split(",")]:
        for seed in range(int(sys.argv[2]) if len(sys.argv) > 2 else 2):
            print(json.dumps(run(delta, seed)), flush=True)

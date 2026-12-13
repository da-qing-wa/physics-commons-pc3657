"""For every q=3 permutation class, optimise the 9 phases of Diag(phi)·Perm (optionally with fixed
local dressings) to minimise the FDU3 residual with both channels kept >= c. Batched Adam."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch
import fdu_batch

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=600)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--c", type=float, default=0.1)
ap.add_argument("--w", type=float, default=1e3)
ap.add_argument("--restarts", type=int, default=2)
ap.add_argument("--dress", default="none")   # none | fourier: random choice of F, F^dag, I on the 4 legs
ap.add_argument("--out", default="results/perm/phase_opt.json")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))

q, n = 3, 9
classes = json.load(open("results/perm/q3_perm_classes.json"))
perms = np.array([c["perm"] for c in classes])
Pm = np.zeros((len(perms), n, n))
for k, p in enumerate(perms):
    Pm[k, p, np.arange(n)] = 1
Pm = torch.tensor(Pm, dtype=torch.complex128)
w3 = np.exp(2j * np.pi / 3)
Fq = torch.tensor([[w3 ** (i * j) for j in range(3)] for i in range(3)], dtype=torch.complex128) / np.sqrt(3)
LOC = [torch.eye(3, dtype=torch.complex128), Fq, Fq.conj().T]

results = []
g = torch.Generator().manual_seed(0)
t0 = time.time()
for rs in range(a.restarts):
    for s in range(0, len(perms), a.batch):
        Pb = Pm[s:s + a.batch]
        B = Pb.shape[0]
        if a.dress == "fourier":
            ch = torch.randint(0, 3, (B, 4), generator=g)
            Lo = torch.stack([torch.kron(LOC[ch[k, 0]], LOC[ch[k, 1]]) for k in range(B)])
            Li = torch.stack([torch.kron(LOC[ch[k, 2]], LOC[ch[k, 3]]) for k in range(B)])
        else:
            ch = torch.zeros(B, 4, dtype=torch.long)
            Lo = Li = torch.eye(n, dtype=torch.complex128).expand(B, n, n)
        phi = (2 * np.pi * torch.rand(B, n, generator=g, dtype=torch.float64)).requires_grad_()
        opt = torch.optim.Adam([phi], lr=0.05)
        for it in range(a.steps):
            opt.zero_grad()
            U = Lo @ (torch.exp(1j * phi.to(torch.complex128)).unsqueeze(1) * Pb) @ Li
            res, cu, cs = fdu_batch.residuals(U, q)
            L = res + a.w * (torch.relu(a.c - cu) ** 2 + torch.relu(a.c - cs) ** 2)
            L.sum().backward()
            opt.step()
        with torch.no_grad():
            U = Lo @ (torch.exp(1j * phi.to(torch.complex128)).unsqueeze(1) * Pb) @ Li
            res, cu, cs = fdu_batch.residuals(U, q)
        for k in range(B):
            results.append(dict(cls=s + k, restart=rs, dress=ch[k].tolist(), res=float(res[k]),
                                chanU=float(cu[k]), chanSUS=float(cs[k]), phi=phi[k].tolist()))
        best = sorted([r for r in results if min(r["chanU"], r["chanSUS"]) > 0.9 * a.c], key=lambda r: r["res"])[:3]
        print(f"restart {rs} batch {s} done t={time.time()-t0:.0f}s best", [(b['cls'], round(b['res'], 4)) for b in best], flush=True)
        json.dump(results, open(a.out, "w"))

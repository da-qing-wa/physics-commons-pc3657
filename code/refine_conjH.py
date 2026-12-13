"""Stage 2 for conjecture-H counterexample candidates: rerun test_conjecture_H.run(delta, seed) (deterministic),
then minimise the Y/Z residual alone (no dist01 constraint) starting there, and report whether dist01 survives."""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
import fdu, search
import test_conjecture_H as T

delta, seed = float(sys.argv[1]), int(sys.argv[2])
print(json.dumps(T.run(delta, seed)), flush=True)
U0 = torch.tensor(np.load(f"results/conjH/d{delta}_s{seed}.npy"))
x = torch.zeros(256, dtype=torch.float64, requires_grad=True)
def parts():
    U = U0 @ search.su_from(x, 16)
    r = fdu.residuals(U, 4)
    return U, sum((v.abs() ** 2).sum() for k, v in r.items() if k[0] in "YZ"), r
for rnd in range(6):
    opt = torch.optim.LBFGS([x], lr=1, max_iter=1000, tolerance_grad=1e-18, tolerance_change=1e-24,
                            history_size=100, line_search_fn="strong_wolfe")
    def cl():
        opt.zero_grad(); _, L, _ = parts(); L.backward(); return L
    opt.step(cl)
    with torch.no_grad():
        U, L, r = parts()
        print(json.dumps(dict(round=rnd, res=float(L), dist01=float(T.dist01(U)), step=float(torch.linalg.norm(U - U0)),
              chanU=float(torch.linalg.norm(r["chan_U"])), chanSUS=float(torch.linalg.norm(r["chan_SUS"])))), flush=True)
np.save(f"results/conjH/d{delta}_s{seed}_refined.npy", U.numpy())

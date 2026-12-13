"""Transcribe C1 (Eq. E1) and C2 (Eq. E2) from the arXiv LaTeX source and check residuals."""
import json, re, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import fdu

ROOT = os.path.expanduser("~/projects/toys/physics_commons_pc3657")
tex = open(os.path.join(ROOT, "refs/src2606/main.tex")).read()


def grab(label):
    i = tex.index(r"\label{%s}" % label)
    j = tex.rindex(r"\begin{pmatrix}", 0, i)
    k = tex.index(r"\end{pmatrix}", j)
    body = tex[j + len(r"\begin{pmatrix}"):k]
    rows = [r for r in body.split(r"\\") if r.strip()]
    val = {".": 0, "1": 1, "-1": -1, "i": 1j, "-i": -1j}
    M = np.array([[val[c.strip()] for c in r.split("&")] for r in rows], dtype=complex)
    return M


def to_json(M, q, D):
    """Gaussian-integer matrix M (already multiplied by D) -> certificate."""
    mat = [[[[int(round(z.real))], [int(round(z.imag))]] for z in row] for row in M]
    return {"q": q, "denominator": D, "field": {"polynomial": [0, 1], "bracket": [[-1, 1], [1, 1]]},
            "matrix": mat}


if __name__ == "__main__":
    C1 = grab("eq:FDU3_cliff_rank_4")
    C2 = grab("eq:FDU3_cliff_rank_8")
    for name, M, s in (("C1", C1, 2.0), ("C2", C2, 2 * np.sqrt(2))):
        U = M / s
        print(name, M.shape, {k: f"{v:.3e}" for k, v in fdu.summary(U, 4).items()})
        sv, r = fdu.osr(U, 4)
        print("   OSR", r, np.round(sv[:r], 6))
    os.makedirs(os.path.join(ROOT, "results/C1"), exist_ok=True)
    json.dump(to_json(C1, 4, 2), open(os.path.join(ROOT, "results/C1/gate.json"), "w"))

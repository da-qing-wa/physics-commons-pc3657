"""Ṽ4 (arXiv:2606.23803 Eq. 4pyr_chm) reconstructed from the figure figs/chm_4pyr_labeled_v2.pdf:
U_{abcd,efgh} ∝ sum_{x,y} H1_{ae} H2_{ax} H3_{xf} H4_{xy} H5_{yg} H6_{yd} H7_{dh} H8_{xb} H9_{yc} H10_{bc}
(each square its own 2x2 complex Hadamard; dots = delta tensors). Site 1 = (a,b)/(e,f), site 2 = (c,d)/(g,h)."""
import sys, os, itertools
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
import fdu
from chan_spectra import report

def chm(rng=None):
    H = np.array([[1, 1], [1, -1]], complex)
    if rng is None: return H
    D1 = np.diag(np.exp(1j * rng.uniform(0, 2 * np.pi, 2))); D2 = np.diag(np.exp(1j * rng.uniform(0, 2 * np.pi, 2)))
    return D1 @ H @ D2

def build(Hs, order):
    H1, H2, H3, H4, H5, H6, H7, H8, H9, H10 = Hs
    T = np.einsum("ae,ax,xf,xy,yg,yd,dh,xb,yc,bc->abcdefgh", H1, H2, H3, H4, H5, H6, H7, H8, H9, H10)
    # site ordering: order=0: site1=(a,b) site2=(c,d); order=1: swap qubits within each site
    if order == 1:
        T = T.transpose(1, 0, 3, 2, 5, 4, 7, 6)
    U = T.reshape(16, 16)
    s = np.sqrt(np.real((U.conj().T @ U)[0, 0]))
    return U / s

if __name__ == "__main__":
    for order in (0, 1):
        U = build([chm()] * 10, order)
        print("order", order, "unitarity defect", np.abs(U.conj().T @ U - np.eye(16)).max())
        report(f"Vtilde4 real H order {order}", U, 4)
    rng = np.random.default_rng(0)
    for t in range(3):
        for order in (0, 1):
            U = build([chm(rng) for _ in range(10)], order)
            ud = np.abs(U.conj().T @ U - np.eye(16)).max()
            if ud < 1e-9:
                report(f"Vtilde4 random-phase CHMs #{t} order {order}", U, 4)
            else:
                print("random phases", t, order, "not unitary", ud)

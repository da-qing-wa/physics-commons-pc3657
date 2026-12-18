"""Integer test for all qutrit monomials, following Zhang and Cui (Physics Commons #2750)."""
from itertools import islice, permutations

import numpy as np


def screen(perms):
    """Return the two generic channel flags and the diagonal Y and Z squared sums."""
    # V[a,j,b,i] is the permutation indicator at unit phases. A leading batch axis is implicit.
    V = np.eye(9, dtype=np.int32)[perms].transpose(0, 2, 1).reshape(-1, 3, 3, 3, 3)
    delta = np.eye(3, dtype=np.int32).ravel()
    depol = 3 * np.outer(delta, delta)
    channels = []
    y2 = z2 = 0
    for W in (V, V.transpose(0, 2, 1, 4, 3)):
        # Nine times Psi o Lambda counts paths with matching traced outputs.
        psi = np.einsum("zajbi,zAjBi->zaAbB", W, W).reshape(-1, 9, 9)
        lam = np.einsum("zajbi,zaJBi->zjJbB", W, W).reshape(-1, 9, 9)
        channels.append(np.any(psi @ lam != depol, axis=(1, 2)))

        for T in (W, W.transpose(0, 3, 4, 1, 2)):
            # On diagonal folded legs the phases cancel. Each index here has size 3.
            P = np.einsum("zajbi->zabj", T)
            E = P.sum(axis=3)
            X = np.einsum("zabj,zcj->zabc", P, E - 1)
            if T is W:  # Y only for U and SUS
                Y = np.einsum("zabj,zcjd->zabcd", P, X)
                y2 += (Y**2).sum(axis=(1, 2, 3, 4))
            G = np.einsum("zckjl,zgk->zcjlg", T, E)
            H = np.einsum("zcjlg,zidl->zcjgid", G, X)
            Z = np.einsum("zajbi,zcjgid->zabcdg", T, H)
            z2 += (Z**2).sum(axis=(1, 2, 3, 4, 5))
    return channels[0], channels[1], y2, z2


if __name__ == "__main__":
    stream = permutations(range(9))
    batches = []
    while batch := list(islice(stream, 2048)):
        batches.append(screen(np.array(batch)))
    u, sus, y2, z2 = (np.concatenate(parts) for parts in zip(*batches))
    both = u & sus
    print("permutations:", len(both), "both channels generically nonzero:", both.sum())
    print("min diagonal Y, Z, combined squared sums:", y2[both].min(), z2[both].min(), (y2 + z2)[both].min())
    survivors = np.count_nonzero(both & (y2 + z2 == 0))
    print("survivors:", survivors)
    if survivors:
        raise SystemExit("monomial exclusion failed")

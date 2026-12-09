"""PCA by hand, as in the 2022 note: M = ||L - L'|| on the loadings, with and without fixing signs."""
import numpy as np
from bootstrap import simulate


def loadings(X, t=3):
    _, v = np.linalg.eigh(np.cov(X))
    return v[:, ::-1][:, :t]


A = simulate(n=100, seed=1)
L = loadings(A)
rng = np.random.default_rng(0)
raw, fixed = [], []
for _ in range(1000):
    Lp = loadings(A[:, rng.integers(0, 100, 100)])
    raw.append(np.linalg.norm(L - Lp))
    fixed.append(np.linalg.norm(L - Lp * np.sign(np.sum(L * Lp, axis=0))))
for name, x in [("signs as they come", raw), ("signs fixed", fixed)]:
    print(f"{name:<20} mean {np.mean(x):.3f}  SD {np.std(x, ddof=1):.3f}")

"""Bootstrap stability of matrix factorization, the 2022 recipe.

Factor A (m x n) as B (m x t) times C (t x n). Resample the n columns with
replacement, refit, and score each refit with
M = ||B - B'||^2 + ||C - C'||^2.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA, NMF, LatentDirichletAllocation, DictionaryLearning

METHODS = ["PCA", "NMF", "LDA", "DictionaryLearning"]


def simulate(n=100, seed=0):
    rng = np.random.default_rng(seed)
    v1, v2, v3 = rng.uniform(0, 2, n), rng.uniform(1, 3, n), rng.uniform(1, 4, n)
    return np.vstack([v1, v2, 2 * v2, v3, 0.5 * v3, 1.5 * v3])


def model(method, t):
    if method == "PCA":
        return PCA(t, random_state=0)
    if method == "NMF":
        return NMF(t, init="random", random_state=0, max_iter=1000)
    if method == "LDA":
        return LatentDirichletAllocation(t, random_state=0)
    return DictionaryLearning(t, random_state=0, max_iter=100)


def factor(method, A, t):
    m = model(method, t)
    C = m.fit_transform(A.T).T
    B = m.components_.T
    if method == "LDA":
        B = B / B.sum(axis=0)
    return B, C


def align(B, Bp, Cp):
    unit = lambda X: X / np.linalg.norm(X, axis=0)
    cos = unit(B).T @ unit(Bp)
    _, col = linear_sum_assignment(-np.abs(cos))
    sign = np.sign(cos[np.arange(len(col)), col])
    sign[sign == 0] = 1
    return Bp[:, col] * sign, Cp[col] * sign[:, None]


def m_value(B, C, Bp, Cp):
    return np.sum((B - Bp) ** 2) + np.sum((C - Cp) ** 2)


def bootstrap_m(method, A, t, n_boot, seed=0):
    B, C = factor(method, A, t)
    rng = np.random.default_rng(seed)
    raw, matched = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, A.shape[1], A.shape[1])
        Bp, Cp = factor(method, A[:, idx], t)
        raw.append(m_value(B, C[:, idx], Bp, Cp))
        matched.append(m_value(B, C[:, idx], *align(B, Bp, Cp)))
    return np.array(raw), np.array(matched)

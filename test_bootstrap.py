import numpy as np
from bootstrap import simulate, factor, align, bootstrap_m


def test_simulated_data_follows_the_2022_design():
    A = simulate(n=100, seed=1)
    assert A.shape == (6, 100)
    assert (A >= 0).all()
    assert np.allclose(A[2], 2 * A[1])
    assert np.allclose(A[5], 1.5 * A[3])


def test_factor_returns_b_and_c_that_rebuild_a():
    A = simulate(n=100, seed=1)
    B, C = factor("NMF", A, t=3)
    assert B.shape == (6, 3) and C.shape == (3, 100)
    assert np.linalg.norm(A - B @ C) / np.linalg.norm(A) < 0.05


def test_align_undoes_column_order_and_sign():
    rng = np.random.default_rng(0)
    B, C = rng.random((6, 3)), rng.random((3, 10))
    order, sign = [2, 0, 1], np.array([1, -1, 1])
    Bp, Cp = align(B, B[:, order] * sign, (C[order].T * sign).T)
    assert np.allclose(Bp, B) and np.allclose(Cp, C)


def test_bootstrap_gives_one_m_per_resample():
    A = simulate(n=100, seed=1)
    raw, matched = bootstrap_m("PCA", A, t=3, n_boot=20)
    assert raw.shape == matched.shape == (20,)
    assert (raw >= 0).all() and (matched >= 0).all()

"""Unit tests for crystal_xray.ihara_cat0 (Signed Ihara-Bass & GL-invariant Log-Det CAT(0) geometry)."""

from __future__ import annotations

import numpy as np

from crystal_xray import (
    audit_logdet_cat0_geometry,
    audit_signed_ihara_graph,
    logdet_affinity_distance_matrix,
)


def test_signed_ihara_detects_easy_vs_frustrated_phase():
    rng = np.random.default_rng(7)
    N = 80
    s_true = rng.choice([-1.0, 1.0], size=N)
    J_easy = np.zeros((N, N))
    J_hard = np.zeros((N, N))
    for i in range(N):
        for j in range(i + 1, N):
            if rng.random() < 6.0 / N:
                J_easy[i, j] = J_easy[j, i] = s_true[i] * s_true[j]
                J_hard[i, j] = J_hard[j, i] = rng.choice([-1.0, 1.0])

    r_easy = audit_signed_ihara_graph(J_easy)
    r_hard = audit_signed_ihara_graph(J_hard)
    assert r_easy.above_ramanujan_circle is True
    assert r_easy.edge_satisfaction > 0.95
    assert r_hard.above_ramanujan_circle is False


def test_logdet_affinity_exact_gl_invariance_and_cat0_obstacle_spike():
    rng = np.random.default_rng(11)
    D = 6
    gx, gy = np.meshgrid(np.linspace(0, 1, 8), np.linspace(0, 1, 8))
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    hole = ~((pts[:, 0] > 0.28) & (pts[:, 0] < 0.72) & (pts[:, 1] > 0.28) & (pts[:, 1] < 0.72))

    H1 = np.diag([2.0, -1.5, 1.0, -0.8, 0.5, -0.3])
    H2 = np.diag([-0.7, 1.8, -1.3, 1.1, -0.6, 0.4])
    covs = []
    for u, v in pts:
        ev, Q = np.linalg.eigh((u - 0.5) * H1 + (v - 0.5) * H2)
        covs.append(Q @ np.diag(np.exp(ev)) @ Q.T)
    covs = np.stack(covs)

    M = rng.normal(size=(D, D)) + 2.5 * np.eye(D)
    covs_gl = np.einsum("ab,nbc,dc->nad", M, covs, M)

    D1 = logdet_affinity_distance_matrix(covs, jitter=0.0)
    D2 = logdet_affinity_distance_matrix(covs_gl, jitter=0.0)
    assert float(np.max(np.abs(D1 - D2))) < 1e-11

    g_open = audit_logdet_cat0_geometry(covs_gl, k_nn=5, n_triples=1200, seed=0)
    g_hole = audit_logdet_cat0_geometry(covs_gl[hole], k_nn=5, n_triples=1200, seed=0)
    assert g_hole.mean_cn_violation > 2.5 * g_open.mean_cn_violation


def test_missing_midpoint_allowance():
    from crystal_xray.ihara_cat0 import _midpoint_excess

    pts = np.array([0., 3., 5., 1.])
    d = abs(pts[:, None] - pts)
    # Nearest sample 1 is not the midpoint 1.5. Naive squared excess is positive.
    assert d[2, 3]**2 > (d[0, 2]**2 + d[1, 2]**2)/2 - d[0, 1]**2/4
    assert _midpoint_excess(d, 0, 1, 2, 3) == 0
    loop = np.array([[0,2,1,1],[2,0,1,1],[1,1,0,2],[1,1,2,0]])
    assert _midpoint_excess(loop, 0, 1, 2, 3) == 2


def test_disconnected_metric():
    import pytest
    with pytest.raises(ValueError, match="disconnected"):
        audit_logdet_cat0_geometry(np.array([1.,1.1,30.,33.])[:,None,None], k_nn=1)

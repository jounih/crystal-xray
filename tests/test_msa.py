"""Tests for crystal_xray.msa (Metric Similarity Analysis, arXiv:2603.28764v2 + chiral audit)."""

from __future__ import annotations

import numpy as np

from crystal_xray import (
    audit_msa_chiral_blindspot,
    compare_intrinsic_vs_extrinsic_geometry,
    estimate_trajectory_pullback_metrics,
    hilbert_projective_distance,
    msa_similarity,
    pullback_metric_from_jacobian,
    spectral_ratio_distance,
)


def _rand_spd(rng: np.random.Generator, m: int) -> np.ndarray:
    A = rng.standard_normal((m, m))
    return A @ A.T + 0.5 * np.eye(m)


def test_msa_exact_invariances_and_triangle_inequality() -> None:
    rng = np.random.default_rng(2603)
    D, m = 12, 4
    J1 = rng.standard_normal((D, m))
    J2 = rng.standard_normal((D, m))
    G1 = pullback_metric_from_jacobian(J1)
    G2 = pullback_metric_from_jacobian(J2)
    d0 = spectral_ratio_distance(G1, G2)

    # Ambient O(D) rotation invariance
    Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    assert abs(spectral_ratio_distance(pullback_metric_from_jacobian(Q @ J1), G2) - d0) < 1e-13

    # Uniform rescaling invariance
    assert abs(spectral_ratio_distance(7.35 * G1, 0.041 * G2) - d0) < 1e-13

    # Tangent-space GL(m) coordinate invariance
    A = rng.standard_normal((m, m)) + 2.0 * np.eye(m)
    assert abs(spectral_ratio_distance(A.T @ G1 @ A, A.T @ G2 @ A) - d0) < 1e-12

    # Symmetry & exact Hilbert reparametrization d_SR = 1 - exp(-d_H / 2)
    assert abs(spectral_ratio_distance(G2, G1) - d0) < 1e-14
    d_h = hilbert_projective_distance(G1, G2)
    assert abs(d0 - (1.0 - np.exp(-0.5 * d_h))) < 1e-14

    # Triangle inequality across 20 random SPD triples
    for _ in range(20):
        A1, A2, A3 = _rand_spd(rng, m), _rand_spd(rng, m), _rand_spd(rng, m)
        assert spectral_ratio_distance(A1, A3) <= (
            spectral_ratio_distance(A1, A2) + spectral_ratio_distance(A2, A3) + 1e-13
        )


def test_isometric_swiss_roll_vs_anisotropic_stretch() -> None:
    # Parameterize a 2D plane vs an exact arc-length isometric Swiss roll
    # Roll curve: x(s) = r(s) cos(theta(s)), z(s) = r(s) sin(theta(s)) with unit speed ||dx/ds|| == 1
    u = np.linspace(0.0, 22.0, 50)
    v = np.linspace(-1.0, 1.0, 9)
    UU, VV = np.meshgrid(u, v, indexing="ij")
    u_flat, v_flat = UU.ravel(), VV.ravel()

    # Plane embedding (u, v, 0) -> Jacobian is constant [[1,0],[0,1],[0,0]] -> G_plane = I_2
    X_plane = np.stack([u_flat, v_flat, np.zeros_like(u_flat)], axis=-1)
    G_plane = np.broadcast_to(np.eye(2), (len(u_flat), 2, 2)).copy()

    # Exact unit-speed multi-turn spiral in (x, z) via cumulative arc length -> G_roll == I_2 identically!
    theta_grid = np.linspace(1.5, 20.0, 8000)
    r_grid = 0.20 * theta_grid
    ds = np.sqrt((0.20) ** 2 + r_grid**2) * np.gradient(theta_grid)
    s_grid = np.cumsum(ds) - ds[0]
    th = np.interp(u_flat, s_grid, theta_grid)
    rr = 0.20 * th
    X_roll = np.stack([rr * np.cos(th), v_flat, rr * np.sin(th)], axis=-1)
    G_roll = np.broadcast_to(np.eye(2), (len(u_flat), 2, 2)).copy()

    rep_fold = compare_intrinsic_vs_extrinsic_geometry(X_plane, X_roll, G_plane, G_roll)
    assert rep_fold.msa.mean_distance < 1e-14
    assert rep_fold.linear_cka < 0.35
    assert rep_fold.regime == "isometric_fold"

    # 3x anisotropic plane stretch (3u, v, 0): CKA stays ~1.0 while exact d_SR == 2/3!
    X_stretch = np.stack([3.0 * u_flat, v_flat, np.zeros_like(u_flat)], axis=-1)
    G_stretch = np.broadcast_to(np.diag([9.0, 1.0]), (len(u_flat), 2, 2)).copy()
    rep_stretch = compare_intrinsic_vs_extrinsic_geometry(X_plane, X_stretch, G_plane, G_stretch)
    assert abs(rep_stretch.msa.mean_distance - (2.0 / 3.0)) < 1e-13
    assert rep_stretch.linear_cka > 0.90
    assert rep_stretch.regime == "tangent_collapse"


def test_trajectory_pullback_and_chiral_bargmann_complement() -> None:
    t = np.linspace(0.0, 6.0, 80)
    X1 = np.stack([np.cos(t), np.sin(t), 0.3 * np.cos(2 * t), 0.3 * np.sin(2 * t)], axis=-1)
    # Apply an arbitrary 4D orthogonal rotation + constant offset
    rng = np.random.default_rng(99)
    Q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    X2 = X1 @ Q.T + np.array([5.0, -3.0, 2.0, 1.0])
    G1 = estimate_trajectory_pullback_metrics(X1, lags=(1, 2, 4))
    G2 = estimate_trajectory_pullback_metrics(X2, lags=(1, 2, 4))
    res = msa_similarity(G1, G2)
    assert res.mean_distance < 1e-10

    # Chiral complex twins: Z_minus = conj(Z_plus) has identical real pullback metric (d_SR == 0)
    # yet opposite signed 3-hop Bargmann phase!
    Z_plus = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.6, 0.8j, 0.0],
            [0.5, 0.5, 0.70710678 * np.exp(1j * 0.9)],
        ],
        dtype=np.complex128,
    )
    Z_minus = np.conj(Z_plus)
    J_plus = rng.standard_normal((1, 4, 2)) + 1j * rng.standard_normal((1, 4, 2))
    J_minus = np.conj(J_plus)
    audit = audit_msa_chiral_blindspot(Z_plus, Z_minus, J_plus, J_minus)
    assert audit["msa_distance"] < 1e-14
    assert audit["bargmann_separation"] > 0.1
    assert audit["bargmann_plus"] == -audit["bargmann_minus"]

"""Tests for crystal_xray.kakeya_flow: 3D superharmonic potential and flow crowding."""

from __future__ import annotations

import numpy as np

from crystal_xray import (
    __version__,
    audit_kakeya_trajectory_crowding,
    kakeya_superharmonic_laplacian_3d,
    kakeya_superharmonic_potential_3d,
)


def test_version_is_090() -> None:
    assert __version__ == "0.9.0"


def test_3d_potential_is_strictly_superharmonic() -> None:
    rng = np.random.default_rng(2026)
    b = rng.uniform(-0.8, 0.8, size=24)
    v = rng.uniform(-1.0, 1.0, size=24)
    for t_val, w1, w2 in ((0.0, 0.15, 0.0), (0.3, 0.1, 0.2), (-0.4, 0.25, -0.1)):
        f_val, lap = kakeya_superharmonic_laplacian_3d(b, v, t=t_val, w1=w1, w2=w2, delta=0.05)
        assert f_val > 0.0
        assert lap <= 1e-6


def test_kakeya_crowding_distinguishes_linear_flow_from_nonlinear_funnel_collapse() -> None:
    rng = np.random.default_rng(77)
    T, N, d = 9, 48, 6
    t_grid = np.linspace(-1.0, 1.0, T)

    # Healthy linear disentangled residual flow h(t) = b + t v
    b = rng.standard_normal((N, d))
    v = 0.4 * rng.standard_normal((N, d))
    H_healthy = np.stack([b + t * v for t in t_grid], axis=0)

    # Nonlinear funnel / attention-sink collapse: starts spread out at t=-1, then
    # sharply funnels all tokens onto a single rank-1 sink for t >= -0.25!
    sink = np.zeros((1, d))
    sink[0, 0] = 2.0
    H_sink = np.empty_like(H_healthy)
    for idx, t in enumerate(t_grid):
        alpha = 1.0 / (1.0 + np.exp(-6.0 * (t + 0.35)))
        H_sink[idx] = (1.0 - alpha) * H_healthy[idx] + alpha * (sink + 0.03 * rng.standard_normal((N, d)))

    rep_ok = audit_kakeya_trajectory_crowding(H_healthy, delta=0.4)
    rep_sink = audit_kakeya_trajectory_crowding(H_sink, delta=0.4)

    assert rep_ok.superharmonic_holds is True
    assert rep_sink.superharmonic_holds is True
    assert rep_ok.nonlinear_funnel_excess < 1.05
    assert rep_sink.kakeya_avg_to_min_ratio > 1.5 * rep_ok.kakeya_avg_to_min_ratio
    assert rep_sink.effective_density_avg_to_min > 5.0 * rep_ok.effective_density_avg_to_min
    assert abs(rep_sink.superharmonic_laplacian) > 2.5 * abs(rep_ok.superharmonic_laplacian)

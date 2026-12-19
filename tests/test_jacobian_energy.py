"""Tests for Hutchinson Jacobian Energy and AM-GM Shear-vs-LogDet in crystal-xray."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from crystal_xray import (
    estimate_active_je_and_nie_zerobp,
    estimate_jacobian_energy_hutchinson,
    exact_jacobian_energy_and_shear,
    select_low_je_typical_samples,
)


def test_hutchinson_matches_exact_jacobian_energy():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 8))
    z = torch.randn(32, 8)
    exact = exact_jacobian_energy_and_shear(net, z)
    hutch = estimate_jacobian_energy_hutchinson(net, z, num_probes=128, seed=42)
    rel_err = abs(hutch.mean_je - exact.mean_je) / exact.mean_je
    assert rel_err < 0.05
    # Correlation across samples should be very high
    corr = float(np.corrcoef(hutch.per_sample_je, exact.per_sample_je)[0, 1])
    assert corr > 0.95


def test_shear_vs_logdet_blind_spot_and_amgm_identity():
    # Volume-preserving hyperbolic shear diag(s, 1/s): log|det J| == 0 identically,
    # while JE = (s^2 + s^-2)/2 and shear_excess = (s - 1/s)^2 / 2!
    s = 4.0
    A = torch.tensor([[s, 0.0], [0.0, 1.0 / s]], dtype=torch.float64)
    z = torch.randn(16, 2, dtype=torch.float64)
    rep = exact_jacobian_energy_and_shear(lambda x: x @ A.T, z)
    assert np.max(np.abs(rep.per_sample_logdet_per_dim)) < 1e-12
    expected_je = 0.5 * (s * s + 1.0 / (s * s))
    expected_shear = 0.5 * ((s - 1.0 / s) ** 2)
    assert abs(rep.mean_je - expected_je) < 1e-12
    assert np.max(np.abs(rep.per_sample_shear_excess - expected_shear)) < 1e-12

    # Conformal scaled orthogonal map: shear_excess == 0 identically!
    theta = 0.73
    c = 2.5
    Q = c * torch.tensor(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
        dtype=torch.float64,
    )
    rep_conf = exact_jacobian_energy_and_shear(lambda x: x @ Q.T, z)
    assert np.max(np.abs(rep_conf.per_sample_shear_excess)) < 1e-12
    assert abs(rep_conf.mean_je - c * c) < 1e-12


def test_low_je_selects_mode_interior_over_tear_boundary():
    # Smooth multimodal push-forward: 1D Gaussian z -> 2 separated modes via sharp tanh(4 z)
    # Near z = 0 (the tear between modes), JE = (4 sech^2(0))^2 = 16; inside modes (|z| > 1), JE ~ 0!
    z = torch.linspace(-1.5, 1.5, 200, dtype=torch.float64).unsqueeze(1)
    rep = exact_jacobian_energy_and_shear(lambda x: torch.tanh(4.0 * x), z)
    chosen, _ = select_low_je_typical_samples(rep.per_sample_je, keep_fraction=0.25)
    y = torch.tanh(4.0 * z).squeeze(1).numpy()
    # Low-JE samples must sit cleanly near the modes (|y| > 0.99), far from the z=0 tear!
    assert float(np.mean(np.abs(y[chosen]))) > 0.99
    assert float(np.mean(np.abs(y))) < 0.90


def test_zerobp_active_je_and_nie_exposes_linearly_blind_saddle():
    # 1. Matches exact autograd JE on a smooth nonlinear network with ZERO backprop
    torch.manual_seed(7)
    net = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 8)).double()
    z = torch.randn(24, 8, dtype=torch.float64)
    ex = exact_jacobian_energy_and_shear(net, z)
    act = estimate_active_je_and_nie_zerobp(net, z, step_h=1e-4, num_probes=96, seed=7)
    assert abs(act.mean_je_zerobp - ex.mean_je) / ex.mean_je < 0.06

    # 2. Linearly-blind saddle f(z) = W (z^2): at z = 0, J(0) == 0 identically (JE == 0!),
    # while Nonlinear Interaction Energy (NIE) cleanly exposes the hidden quadratic couplings!
    W = torch.randn(8, 8, dtype=torch.float64)
    z0 = torch.zeros(16, 8, dtype=torch.float64)
    blind_fn = lambda x: (x * x) @ W.T
    ex0 = exact_jacobian_energy_and_shear(blind_fn, z0)
    act0 = estimate_active_je_and_nie_zerobp(blind_fn, z0, step_h=1e-2, num_probes=32, seed=1)
    assert ex0.mean_je < 1e-20
    assert act0.mean_je_zerobp < 1e-20
    # Note: for x_j^2, f(+h s) + f(-h s) - 2 f(0) = 2 h^2 (1) => even = 2 W @ 1 => NIE = 4/d ||W @ 1||^2!
    expected_nie = float(4.0 * torch.sum((W @ torch.ones(8, dtype=torch.float64)) ** 2).item() / 8.0)
    assert abs(act0.mean_nie - expected_nie) < 1e-10


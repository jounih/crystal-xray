"""Unit and live PyTorch MLP tests for Coherent Fisher & Supermodular Slope Filtration."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from crystal_xray import (
    analyze_coherent_fisher,
    collect_linear_layer_input_fisher,
    compute_supermodular_slope_filtration,
    dememorize_linear_layer,
    gaussian_logdet_total_correlation,
    logdet_additivity_shortfall,
)


def test_supermodular_slope_filtration_and_additivity_shortfall():
    rng = np.random.default_rng(42)
    z1 = rng.normal(size=(4000, 1))
    z2 = rng.normal(size=(4000, 1))
    X = np.zeros((4000, 9), dtype=np.float64)
    X[:, 0:3] = math.sqrt(0.96) * z1 + math.sqrt(0.04) * rng.normal(size=(4000, 3))
    X[:, 3:6] = math.sqrt(0.65) * z2 + math.sqrt(0.35) * rng.normal(size=(4000, 3))
    X[:, 6:9] = rng.normal(size=(4000, 3))
    cov = np.cov(X, rowvar=False)

    rep = compute_supermodular_slope_filtration(cov)
    assert rep.max_supermodularity_violation < 1e-10
    assert rep.strictly_nested is True
    assert rep.envelope_convex is True
    assert () in rep.canonical_shells
    assert (0, 1, 2) in rep.canonical_shells
    assert (0, 1, 2, 3, 4, 5) in rep.canonical_shells
    assert gaussian_logdet_total_correlation(cov, [0, 1, 2]) > gaussian_logdet_total_correlation(cov, [3, 4, 5]) > 0.5

    # Log-Det additivity shortfall detects strong coupling inside shell 1 vs ~0 across independent blocks
    shortfall_coupled = logdet_additivity_shortfall(cov, [0], [1, 2])
    shortfall_indep = logdet_additivity_shortfall(cov, [0, 1, 2], [6, 7, 8])
    assert shortfall_coupled > 2.5
    assert shortfall_indep < 0.05


def test_live_pytorch_mlp_coherent_fisher_dememorization_on_dirty_data():
    """Train a real 2-layer PyTorch MLP on noisy labels + memorized high-leverage outliers,
    then verify auto Coherent Fisher projection beats raw dirty Fisher AND improves test accuracy
    without retraining and without any clean-label oracle, with exact 0.0-diff restoration."""
    torch.manual_seed(17)
    rng = np.random.default_rng(17)

    r, d = 6, 30
    n_clean, n_poison = 480, 16
    mu = np.array([1.3, 1.2, 1.1, 1.0, 0.95, 0.9], dtype=np.float32)

    # Clean 4-class nonlinear task determined strictly by the first r=6 coordinates
    u_c = rng.normal(size=(n_clean, r)).astype(np.float32)
    y_c_true = ((u_c[:, 0] * u_c[:, 1] > 0).astype(np.int64) * 2 + (u_c[:, 2] + u_c[:, 3] > 0).astype(np.int64))
    # Corrupt 15% of training labels
    y_c_obs = y_c_true.copy()
    flip_mask = rng.random(n_clean) < 0.15
    y_c_obs[flip_mask] = (y_c_obs[flip_mask] + 1) % 4
    X_c = np.hstack([u_c * mu, rng.normal(0.0, 0.45, size=(n_clean, d)).astype(np.float32)])

    # High-leverage memorized outlier inputs along private noise dimensions (hijacks raw Fisher!)
    X_p = np.zeros((n_poison, r + d), dtype=np.float32)
    for i in range(n_poison):
        X_p[i, r + i] = 26.0
        X_p[i, :r] = rng.normal(0.0, 0.1, size=r).astype(np.float32)
    y_p_obs = rng.integers(0, 4, size=n_poison, dtype=np.int64)

    X_train = torch.from_numpy(np.vstack([X_c, X_p]))
    y_train = torch.from_numpy(np.concatenate([y_c_obs, y_p_obs]))
    X_poison_t = torch.from_numpy(X_p)
    y_poison_t = torch.from_numpy(y_p_obs)

    # Held-out clean test set
    u_te = rng.normal(size=(1500, r)).astype(np.float32)
    y_te = torch.from_numpy(((u_te[:, 0] * u_te[:, 1] > 0).astype(np.int64) * 2 + (u_te[:, 2] + u_te[:, 3] > 0).astype(np.int64)))
    X_te = torch.from_numpy(np.hstack([u_te * mu, rng.normal(0.0, 0.45, size=(1500, d)).astype(np.float32)]))

    model = nn.Sequential(
        nn.Linear(r + d, 64),
        nn.GELU(),
        nn.Linear(64, 64),
        nn.GELU(),
        nn.Linear(64, 4),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(260):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(X_train), y_train)
        loss.backward()
        opt.step()

    def acc(x: torch.Tensor, y: torch.Tensor) -> float:
        with torch.no_grad():
            return float((model(x).argmax(dim=-1) == y).float().mean().item())

    base_test_acc = acc(X_te, y_te)
    base_poison_acc = acc(X_poison_t, y_poison_t)
    assert base_poison_acc > 0.90  # Model genuinely memorized the poisoned outliers!

    # Compute Coherent Fisher strictly on the DIRTY training set (zero clean labels!)
    layer0: nn.Linear = model[0]  # type: ignore[assignment]
    w_before = layer0.weight.detach().clone()
    rep = collect_linear_layer_input_fisher(model, layer0, X_train, max_knee_rank=16)

    assert rep.outlier_hijack_detected is True
    assert rep.auto_rank == r  # Automatically recovers exact signal rank 6!
    assert rep.coherent_top_mean_psi > 2.5 * rep.raw_top_mean_psi

    # Compare raw dirty Fisher projection vs Coherent Fisher projection at auto_rank
    with dememorize_linear_layer(layer0, rep, rank=rep.auto_rank, mode="raw"):
        raw_test_acc = acc(X_te, y_te)

    with dememorize_linear_layer(layer0, rep, rank=rep.auto_rank, mode="coherent"):
        coh_test_acc = acc(X_te, y_te)
        coh_poison_acc = acc(X_poison_t, y_poison_t)

    # Exact 0.0-diff reversible restoration after context exit
    assert float(torch.max(torch.abs(layer0.weight - w_before)).item()) == 0.0

    # Raw dirty Fisher collapses to ~chance (25%); Coherent Fisher IMPROVES +7.8 pp over unprojected base
    # AND wipes memorized outlier recall down to exact 4-class chance (25.0%)!
    assert raw_test_acc < 0.35
    assert coh_test_acc > base_test_acc + 0.05
    assert coh_test_acc > 0.58
    assert coh_poison_acc <= 0.35

    # Also test dict serialization and scalable n > 12 greedy slope filtration path
    d_rep = rep.to_dict()
    assert d_rep["auto_rank"] == r
    big_cov = np.eye(16) + 0.1 * np.ones((16, 16))
    big_rep = compute_supermodular_slope_filtration(big_cov)
    assert big_rep.strictly_nested is True
    assert len(big_rep.canonical_shells) == 17


def test_analyze_coherent_fisher_sanity():
    rng = np.random.default_rng(7)
    G = rng.normal(size=(100, 8))
    rep = analyze_coherent_fisher(G)
    assert rep.eigenvalues.shape == (8,)
    assert rep.participation.shape == (8,)
    assert 1 <= rep.auto_rank <= 8


def test_shift_proj_cat0_suppresses_correlated_shard_burst():
    from crystal_xray import analyze_shift_proj_cat0

    rng = np.random.default_rng(99)
    n_shards, per_shard, d = 8, 60, 12
    X = np.zeros((n_shards * per_shard, d), dtype=np.float64)
    # Persistent true signal on dims 0..2 across all 8 shards
    X[:, :3] = 1.5 * rng.normal(size=(n_shards * per_shard, 3))
    # Tiny background on dims 3..11
    X[:, 3:] = 0.08 * rng.normal(size=(n_shards * per_shard, 9))
    # Correlated high-amplitude burst on dims 3..5 in Shard 0 ONLY (60 samples!)
    X[:per_shard, 3:6] = 12.0 * rng.normal(size=(per_shard, 3))

    rep = analyze_shift_proj_cat0(X, n_shards=n_shards, reg=1e-4, max_knee_rank=8)
    assert rep.cat0_midpoint_defect <= 1e-12
    assert rep.auto_rank == 3
    P_top3 = rep.projector(rank=3)
    P_sig = np.zeros((d, d))
    P_sig[:3, :3] = np.eye(3)
    # ShiftProj recovers >98% of the true persistent signal subspace despite the 12x burst!
    assert float(np.trace(P_top3 @ P_sig) / 3.0) > 0.98
    # Arithmetic mean was hijacked by the burst (>15 vs ~2.25)
    assert rep.raw_arithmetic_eigvals[0] > 10.0
    assert rep.eigvals[0] < 4.0

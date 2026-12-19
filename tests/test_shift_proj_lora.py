"""Unit tests for crystal-xray v0.8.0: exact subspace-compressed CAT(0) shiftProj,
generalized burst-complement excision, and gauge-invariant Balanced-SVD LoRA surgery."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from crystal_xray import (
    analyze_lora_shift_proj,
    analyze_shift_proj_cat0,
    analyze_subspace_shift_proj_cat0,
    dememorize_linear_burst_complement,
    dememorize_lora_factors,
)


def test_subspace_shift_proj_matches_full_cat0_to_machine_precision():
    """For N < d, subspace-compressed CAT(0) barycenter must match full d x d exactly."""
    rng = np.random.default_rng(1555)
    n_shards, per_shard, d = 6, 8, 96  # N = 48 < d = 96
    X = np.zeros((n_shards * per_shard, d), dtype=np.float64)
    # Persistent rank-4 signal across all shards
    B_sig = np.linalg.qr(rng.normal(size=(d, 4)))[0]
    X += rng.normal(size=(n_shards * per_shard, 4)) @ B_sig.T * 1.5
    # Correlated rank-2 burst in Shard 0 only
    B_burst = np.linalg.qr(rng.normal(size=(d, 2)))[0]
    B_burst = B_burst - B_sig @ (B_sig.T @ B_burst)
    B_burst = np.linalg.qr(B_burst)[0]
    X[:per_shard] += rng.normal(size=(per_shard, 2)) @ B_burst.T * 12.0

    reg = 1e-4
    full_rep = analyze_shift_proj_cat0(X, n_shards=n_shards, reg=reg, max_knee_rank=12)
    sub_rep = analyze_subspace_shift_proj_cat0(
        X, n_shards=n_shards, reg=reg, max_knee_rank=12, burst_gamma_threshold=3.5
    )

    m = len(sub_rep.eigvals)
    np.testing.assert_allclose(sub_rep.eigvals, full_rep.eigvals[:m], rtol=1e-11, atol=1e-12)
    assert abs(sub_rep.cat0_midpoint_defect) < 1e-12
    assert sub_rep.auto_burst_rank == 2
    assert float(sub_rep.burst_ratios[0]) > 50.0
    assert float(sub_rep.burst_ratios[2]) < 3.5

    # Burst basis aligns >99.9% with true B_burst and <0.1% with persistent B_sig
    U_b = sub_rep.burst_basis()
    assert U_b.shape == (d, 2)
    assert float(np.trace((U_b @ U_b.T) @ (B_burst @ B_burst.T)) / 2.0) > 0.999
    assert float(np.trace((U_b @ U_b.T) @ (B_sig @ B_sig.T)) / 2.0) < 1e-3


def test_lora_shift_proj_is_gl_r_gauge_invariant_and_reversible():
    """Rescaling (B G, G^{-1} A) for arbitrary ill-conditioned G must leave the scrubbed Delta W identical."""
    rng = np.random.default_rng(2026)
    d_in, d_out, r = 64, 48, 8
    n_shards, per_shard = 8, 24

    # Construct true clean rank-3 LoRA component + Shard-0 rank-2 burst component
    U_all = np.linalg.qr(rng.normal(size=(d_out, 5)))[0]
    V_all = np.linalg.qr(rng.normal(size=(d_in, 5)))[0]
    DW_clean = U_all[:, :3] @ np.diag([2.0, 1.7, 1.4]) @ V_all[:, :3].T
    DW_burst = U_all[:, 3:5] @ np.diag([2.5, 2.2]) @ V_all[:, 3:5].T
    DW = DW_clean + DW_burst

    # Factorize into arbitrary rank-8 LoRA (B, A)
    u_dw, s_dw, vt_dw = np.linalg.svd(DW, full_matrices=False)
    A1 = np.zeros((r, d_in), dtype=np.float64)
    B1 = np.zeros((d_out, r), dtype=np.float64)
    A1[:5] = np.sqrt(s_dw[:5])[:, None] * vt_dw[:5]
    B1[:, :5] = u_dw[:, :5] * np.sqrt(s_dw[:5])[None, :]
    # Add tiny orthogonal padding in remaining 3 rank slots
    A1[5:] = 1e-3 * rng.normal(size=(3, d_in))
    B1[:, 5:] = 1e-3 * rng.normal(size=(d_out, 3))

    # Apply a strongly ill-conditioned GL(r) gauge transformation G!
    G = np.diag([20.0, 0.05, 10.0, 0.1, 5.0, 0.2, 3.0, 0.3]) @ np.linalg.qr(rng.normal(size=(r, r)))[0]
    G_inv = np.linalg.inv(G)
    B2 = B1 @ G
    A2 = G_inv @ A1
    np.testing.assert_allclose(B1 @ A1, B2 @ A2, atol=1e-11)

    # Shard activations: clean directions active across all 8 shards, burst active ONLY in Shard 0
    X = 0.05 * rng.normal(size=(n_shards * per_shard, d_in))
    X += rng.normal(size=(n_shards * per_shard, 3)) @ V_all[:, :3].T * 1.5
    X[:per_shard] += rng.normal(size=(per_shard, 2)) @ V_all[:, 3:5].T * 10.0

    rep1 = analyze_lora_shift_proj(A1, B1, X, scale=1.0, n_shards=n_shards, burst_gamma_threshold=2.5)
    rep2 = analyze_lora_shift_proj(A2, B2, X, scale=1.0, n_shards=n_shards, burst_gamma_threshold=2.5)

    np.testing.assert_allclose(rep1.shift_report.eigvals, rep2.shift_report.eigvals, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(rep1.subspace_report.burst_ratios, rep2.subspace_report.burst_ratios, rtol=1e-9, atol=1e-10)

    A1_s, B1_s = rep1.scrubbed_factors(mode="burst_complement")
    A2_s, B2_s = rep2.scrubbed_factors(mode="burst_complement")
    DW1_s = B1_s @ A1_s
    DW2_s = B2_s @ A2_s
    np.testing.assert_allclose(DW1_s, DW2_s, atol=1e-9)

    # Scrubbed LoRA recovers >99% of DW_clean and eliminates >99% of DW_burst!
    clean_err = np.linalg.norm(DW1_s - DW_clean) / np.linalg.norm(DW_clean)
    burst_rem = np.linalg.norm(DW1_s @ V_all[:, 3:5]) / np.linalg.norm(DW_burst @ V_all[:, 3:5])
    assert clean_err < 0.02
    assert burst_rem < 0.02

    # Test reversible in-place PyTorch parameter surgery (0.0 diff restore)
    pA = nn.Parameter(torch.from_numpy(A1.astype(np.float32)))
    pB = nn.Parameter(torch.from_numpy(B1.astype(np.float32)))
    origA, origB = pA.detach().clone(), pB.detach().clone()
    with dememorize_lora_factors(pA, pB, rep1, mode="burst_complement"):
        delta_norm = float(torch.norm(pB @ pA - origB @ origA).item())
        assert delta_norm > 1.0
    assert float(torch.max(torch.abs(pA - origA)).item()) == 0.0
    assert float(torch.max(torch.abs(pB - origB)).item()) == 0.0


def test_linear_burst_complement_preserves_orthogonal_pretrained_weights():
    """Excising a rank-2 burst from a 512D nn.Linear leaves orthogonal pretrained weights 100% intact."""
    rng = np.random.default_rng(77)
    d_in, d_out = 512, 128
    layer = nn.Linear(d_in, d_out, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.from_numpy(rng.normal(0.0, 0.1, size=(d_out, d_in)).astype(np.float32)))
    orig_w = layer.weight.detach().clone()

    n_shards, per_shard = 8, 12
    Q_all = np.linalg.qr(rng.normal(size=(d_in, 8)))[0]
    Q_sig, Q_burst = Q_all[:, :6], Q_all[:, 6:8]
    X = rng.normal(size=(n_shards * per_shard, 6)) @ Q_sig.T * 1.2
    X[:per_shard] += rng.normal(size=(per_shard, 2)) @ Q_burst.T * 14.0

    rep = analyze_subspace_shift_proj_cat0(X, n_shards=n_shards, reg=1e-4, burst_gamma_threshold=3.0)
    assert rep.auto_burst_rank == 2

    with dememorize_linear_burst_complement(layer, rep) as U_b:
        assert U_b.shape == (d_in, 2)
        W_now = layer.weight.detach().numpy()
        # Burst output vanishes while persistent & orthogonal random directions are untouched!
        burst_ratio = np.linalg.norm(W_now @ Q_burst) / np.linalg.norm(orig_w.numpy() @ Q_burst)
        sig_diff = np.linalg.norm((W_now - orig_w.numpy()) @ Q_sig) / np.linalg.norm(orig_w.numpy() @ Q_sig)
        # Overall Frobenius change is tiny (~2/512 of weight energy!)
        frob_preserved = 1.0 - float(np.linalg.norm(W_now - orig_w.numpy()) ** 2 / np.linalg.norm(orig_w.numpy()) ** 2)
        assert burst_ratio < 0.02
        assert sig_diff < 0.02
        assert frob_preserved > 0.99

    assert float(torch.max(torch.abs(layer.weight - orig_w)).item()) == 0.0

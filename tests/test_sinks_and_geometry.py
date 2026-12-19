"""Unit tests for sinks, outlier kurtosis, manifold shattering, Lanczos polar, Renyi, and Hodge holonomy."""

from __future__ import annotations

import math

import numpy as np
import torch

from crystal_xray import (
    detect_sinks_and_outliers,
    hodge_holonomy_audit,
    layer_entanglement_and_shattering,
    shave_attention_sink,
)
from crystal_xray.geometry import (
    estimate_twonn_intrinsic_dim,
    gaussian_synergy_minus_omega,
)


def test_clean_spectrum_vs_bos_sink_detection_and_surgical_shaving():
    rng = np.random.default_rng(11)
    # Clean 3D sequence activations (B=8, T=16, D=24) with gentle spectral decay
    scales = np.geomspace(2.0, 0.2, 24)
    x_clean = rng.normal(size=(8, 16, 24)) * scales[None, None, :]

    res_clean = detect_sinks_and_outliers(x_clean, ratio_threshold=25.0)
    assert not res_clean.sink_detected
    assert res_clean.diagnosis == "clean"
    assert res_clean.sink_ratio < 5.0
    assert res_clean.bos_spike_ratio is not None and 0.5 < res_clean.bos_spike_ratio < 2.0
    assert res_clean.effective_rank > 10.0
    assert res_clean.participation_ratio > 5.0

    # Inject a massive rank-1 BOS sink at position 0 (sigma_1 / sigma_2 > 25x)
    x_bos = x_clean.copy()
    sink_axis = np.zeros(24)
    sink_axis[0] = 1.0
    x_bos[:, 0, :] += 600.0 * sink_axis[None, :]

    res_bos = detect_sinks_and_outliers(x_bos, ratio_threshold=25.0)
    assert res_bos.sink_detected
    assert res_bos.rank1_sink_detected
    assert res_bos.bos_sink_detected
    assert res_bos.diagnosis == "bos_sink_spike"
    assert res_bos.sink_ratio > 25.0
    assert res_bos.bos_spike_ratio is not None and res_bos.bos_spike_ratio > 20.0
    assert res_bos.excess_kurtosis > 50.0
    assert res_bos.sink_direction is not None
    assert abs(float(np.dot(res_bos.sink_direction, sink_axis))) > 0.999

    # Surgical rank-1 shaving removes the spike while preserving the natural spectrum
    x_shaved, shave_res = shave_attention_sink(torch.from_numpy(x_bos), ratio_threshold=25.0)
    assert isinstance(x_shaved, torch.Tensor)
    assert shave_res.rank1_sink_detected
    after = detect_sinks_and_outliers(x_shaved, ratio_threshold=25.0)
    assert not after.sink_detected
    assert after.sink_ratio < 5.0
    # Natural decay preserved (not ZCA-flattened to all equal singular values!)
    s_after = np.linalg.svd(x_shaved.numpy().reshape(-1, 24), compute_uv=False)
    assert s_after[0] / s_after[15] > 2.5


def test_effective_rank_and_participation_ratio_exact_bounds():
    # Orthogonal isotropic matrix -> EffRank == D, PR == D
    d = 12
    x_iso = np.eye(d, dtype=np.float64)
    res = detect_sinks_and_outliers(x_iso)
    assert abs(res.effective_rank - d) < 1e-9
    assert abs(res.participation_ratio - d) < 1e-9
    assert abs(res.normalized_effective_rank - 1.0) < 1e-9


def test_twonn_intrinsic_dim_recovers_low_d_manifold_in_high_d():
    rng = np.random.default_rng(22)
    # 3D Gaussian manifold orthogonally embedded into 40D space
    z = rng.normal(size=(250, 3))
    q, _ = np.linalg.qr(rng.normal(size=(40, 3)))
    x = z @ q.T
    est_id = estimate_twonn_intrinsic_dim(x)
    assert 2.2 < est_id < 4.0, f"Expected TwoNN ID near 3.0, got {est_id:.2f}"


def test_layer_shattering_isometry_vs_random_scramble():
    rng = np.random.default_rng(33)
    h0 = rng.normal(size=(96, 16))
    q1, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    h1_iso = h0 @ q1  # exact orthogonal isometry -> 0 shattering!
    h2_shattered = rng.normal(size=(96, 16))  # independent random -> high shattering!

    rep = layer_entanglement_and_shattering(
        {"l0": h0, "l1_iso": h1_iso, "l2_scramble": h2_shattered},
        k_neighbors=8,
    )
    by_name = {lg.layer_name: lg for lg in rep.layers}
    assert by_name["l0"].shattering_score is None
    assert by_name["l1_iso"].shattering_score is not None
    assert by_name["l1_iso"].shattering_score < 1e-9
    assert by_name["l1_iso"].linear_cka_prev is not None
    assert abs(by_name["l1_iso"].linear_cka_prev - 1.0) < 1e-9
    assert by_name["l2_scramble"].shattering_score is not None
    assert by_name["l2_scramble"].shattering_score > 0.75
    assert rep.max_shattering_layer == "l2_scramble"
    assert by_name["l0"].polar_r_pyth > 0.0


def test_gaussian_synergy_detects_redundancy_vs_independent():
    rng = np.random.default_rng(44)
    # Independent variables -> -Omega ~ 0
    x_ind = rng.normal(size=(500, 6))
    s_ind = gaussian_synergy_minus_omega(x_ind)
    assert abs(s_ind) < 0.08

    # Strongly correlated redundant variables -> -Omega < 0
    z = rng.normal(size=(500, 1))
    x_red = np.repeat(z, 6, axis=1) + 0.15 * rng.normal(size=(500, 6))
    s_red = gaussian_synergy_minus_omega(x_red)
    assert s_red < -1.0


def test_hodge_helmholtz_exact_grad_curl_and_harmonic_splitting():
    # 1. Pure gradient on triangle (0, 1, 2): phi = [0, 2, 5]
    phi_true = [0.0, 2.0, 5.0]
    flows_grad = [
        (0, 1, phi_true[1] - phi_true[0]),
        (1, 2, phi_true[2] - phi_true[1]),
        (0, 2, phi_true[2] - phi_true[0]),
    ]
    res_g = hodge_holonomy_audit(n_nodes=3, directed_flows=flows_grad)
    assert abs(res_g.grad_frac - 1.0) < 1e-12
    assert res_g.curl_frac < 1e-12
    assert res_g.harm_frac < 1e-12
    assert res_g.is_conservative

    # 2. Pure local 3-cycle curl on triangle (0->1->2->0)
    flows_curl = [(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0)]
    res_c = hodge_holonomy_audit(n_nodes=3, directed_flows=flows_curl)
    assert res_c.grad_frac < 1e-12
    assert abs(res_c.curl_frac - 1.0) < 1e-12
    assert res_c.harm_frac < 1e-12
    assert not res_c.is_conservative

    # 3. Pure global harmonic cycle on unchorded 4-cycle (0->1->2->3->0, 0 triangles!)
    flows_harm = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)]
    res_h = hodge_holonomy_audit(n_nodes=4, directed_flows=flows_harm)
    assert res_h.n_triangles == 0
    assert res_h.grad_frac < 1e-12
    assert res_h.curl_frac < 1e-12
    assert abs(res_h.harm_frac - 1.0) < 1e-12
    assert not res_h.is_conservative


def test_hodge_l1_irls_localizes_single_corrupted_edge():
    # Complete graph K_5 with exact potential except one corrupted edge (0, 4)
    phi = [0.0, 1.0, 2.0, 3.0, 4.0]
    flows = []
    for i in range(5):
        for j in range(i + 1, 5):
            w = phi[j] - phi[i]
            if (i, j) == (0, 4):
                w += 15.0  # outlier corruption
            flows.append((i, j, w))
    res = hodge_holonomy_audit(n_nodes=5, directed_flows=flows)
    assert res.robust_edge_inconsistency is not None
    corrupt_idx = res.edges.index((0, 4))
    assert int(np.argmax(res.robust_edge_inconsistency)) == corrupt_idx
    other_max = float(
        np.max(np.delete(res.robust_edge_inconsistency, corrupt_idx))
    )
    assert res.robust_edge_inconsistency[corrupt_idx] > 10.0 * max(other_max, 1e-6)


def test_nonabelian_layer_holonomy_flat_orthogonal_vs_twisted():
    rng = np.random.default_rng(55)
    # Consistent orthogonal trajectory: H_k = H_0 Q_k -> exact 0.0 holonomy around every triangle!
    h0 = rng.normal(size=(80, 12))
    q1, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    q2, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    q3, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    flat_layers = [h0, h0 @ q1, h0 @ q2, h0 @ q3]
    res_flat = hodge_holonomy_audit(flat_layers, subspace_dim=6)
    assert res_flat.holonomy_error < 1e-9
    assert res_flat.sheaf_dirichlet_energy < 1e-9
    assert res_flat.is_conservative

    # Strongly nonlinear / twisted layer trajectory -> strictly positive holonomy!
    h1_nl = np.tanh(2.5 * (h0 @ q1)) + 0.4 * (h0 ** 2)
    h2_nl = np.sin(2.0 * (h1_nl @ q2)) - 0.5 * np.abs(h0 @ q3)
    h3_nl = np.cos(2.0 * (h2_nl @ q3)) + 0.3 * rng.normal(size=(80, 12))
    res_twist = hodge_holonomy_audit([h0, h1_nl, h2_nl, h3_nl], subspace_dim=6)
    assert res_twist.holonomy_error > 0.15
    assert res_twist.sheaf_dirichlet_energy > 0.10

    # Explicit non-abelian SO(3) loop holonomy test (commutator of 90-deg X and Y rotations != I)
    rx = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
    ry = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float64)
    rots = np.stack([rx, ry, np.eye(3)], axis=0)
    res_so3 = hodge_holonomy_audit(
        n_nodes=3,
        directed_flows=[(0, 1, 0.0), (1, 2, 0.0), (0, 2, 0.0)],
        rotations=rots,
        closed_walk=[(0, False), (1, False), (2, True)],
    )
    expected = float(np.linalg.norm(ry @ rx - np.eye(3)) / math.sqrt(3.0))
    assert abs(res_so3.holonomy_error - expected) < 1e-12

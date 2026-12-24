"""Unit tests for II_1-factor free-probability antipodality and multiscale Schur-Bott flux."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from crystal_xray import (
    BottFluxReport,
    CPTPBornQMPSModel,
    FreeAntipodalityReport,
    LayerStreamFreeTopologyReport,
    PastFutureHankelReport,
    bott_flux_obstruction,
    build_hankel_symbol_matrices,
    fit_cptp_born_qmps,
    free_probability_antipodality,
    fuzzy_sphere_generators,
    layer_stream_free_topology_scan,
    past_future_renyi2_hankel_audit,
)
from crystal_xray.free_topology import _classical_max_expectation, _linear_cka


def _haar_orthogonal(rng: np.random.Generator, n: int) -> np.ndarray:
    Z = rng.standard_normal((n, n))
    Q, R = np.linalg.qr(Z)
    signs = np.sign(np.diag(R))
    signs[signs == 0.0] = 1.0
    return Q * signs[None, :]


def test_classical_max_expectation_matches_exact_n2_formula():
    rng = np.random.default_rng(123)
    ea = np.sort(rng.standard_normal(64))
    eb = np.sort(rng.standard_normal(64) * 1.7 + 0.3)
    fast = _classical_max_expectation(ea, eb)
    brute = float(np.mean(np.maximum(ea[:, None], eb[None, :])))
    assert abs(fast - brute) < 1e-13


def test_exact_gaussian_and_wigner_free_vs_classical_constants():
    rng = np.random.default_rng(2026)
    n = 400

    # 1. Exact Gaussian quantile grid + Haar rotation
    u = (np.arange(n) + 0.5) / float(n)
    ea_g = (torch.erfinv(torch.tensor(2.0 * u - 1.0, dtype=torch.float64)) * np.sqrt(2.0)).numpy()
    eb_g = ea_g.copy()
    Q = _haar_orthogonal(rng, n)
    Ag = np.diag(ea_g)
    Bg_free = Q @ np.diag(eb_g) @ Q.T
    rep_g = free_probability_antipodality(Ag, Bg_free, gammas=(2.0, 5.0, 10.0))

    gauss_classical = 1.0 / np.sqrt(np.pi)
    gauss_free = np.sqrt(2.0 / np.pi)
    assert abs(rep_g.L_classical - gauss_classical) / gauss_classical < 0.01
    assert abs(rep_g.L_free_antipodal - gauss_free) / gauss_free < 0.01
    assert abs(rep_g.L_asymptotic - gauss_free) / gauss_free < 0.015
    assert rep_g.phi_free > 0.90
    assert rep_g.phi_excess_over_classical > 0.70
    assert abs(rep_g.free_over_classical_ceiling - np.sqrt(2.0)) < 0.01
    assert rep_g.regime == "FREELY_NONCOMMUTING_II1"
    assert abs(rep_g.normalized_commutator - 1.0) < 0.1

    # 2. Independent Wigner semicircle matrices on [-2, 2]
    G1 = rng.standard_normal((n, n))
    G2 = rng.standard_normal((n, n))
    W1 = (G1 + G1.T) / np.sqrt(2.0 * n)
    W2 = (G2 + G2.T) / np.sqrt(2.0 * n)
    rep_w = free_probability_antipodality(W1, W2, gammas=(2.0, 5.0, 10.0))

    wig_classical = 256.0 / (45.0 * np.pi * np.pi)
    wig_free = 8.0 / (3.0 * np.pi)
    assert abs(rep_w.L_classical - wig_classical) / wig_classical < 0.015
    assert abs(rep_w.L_free_antipodal - wig_free) / wig_free < 0.015
    assert abs(rep_w.L_asymptotic - wig_free) / wig_free < 0.015
    assert rep_w.phi_free > 0.90
    assert rep_w.phi_excess_over_classical > 0.70
    assert abs(rep_w.free_over_classical_ceiling - (15.0 * np.pi / 32.0)) < 0.02
    assert rep_w.regime == "FREELY_NONCOMMUTING_II1"


def test_commuting_classical_and_antipodal_commuting_regimes():
    rng = np.random.default_rng(17)
    n = 128
    G = rng.standard_normal((n, n))
    A = (G + G.T) / np.sqrt(2.0 * n)

    # Co-monotone commuting (A, A)
    rep_same = free_probability_antipodality(A, A)
    assert rep_same.phi_free < 1e-12
    assert rep_same.normalized_commutator < 1e-12
    assert rep_same.regime == "COMMUTING_ALIGNED"
    assert rep_same.is_commuting_antipodal is False

    # Classical independent permuted diagonal (averaged over 5 permutations -> ~0 excess)
    ea = np.sort(np.linalg.eigvalsh(A))
    excess_vals = []
    regimes = []
    for _ in range(5):
        perm = rng.permutation(n)
        rep_cl = free_probability_antipodality(np.diag(ea), np.diag(ea[perm]))
        excess_vals.append(rep_cl.phi_excess_over_classical)
        regimes.append(rep_cl.regime)
        assert rep_cl.normalized_commutator < 1e-12
    assert abs(float(np.mean(excess_vals))) < 0.08
    assert all(r == "CLASSICAL_INDEPENDENT" for r in regimes)

    # Commuting antipodal (A, -A): high antipodality yet zero commutator!
    rep_anti = free_probability_antipodality(A, -A)
    assert rep_anti.phi_free > 0.99
    assert rep_anti.normalized_commutator < 1e-12
    assert rep_anti.is_commuting_antipodal is True
    assert rep_anti.regime != "FREELY_NONCOMMUTING_II1"

    # Small perturbation (near-commuting) must NOT falsely snap to FREELY_NONCOMMUTING_II1
    Om = rng.standard_normal((n, n))
    Om = (Om - Om.T) / np.sqrt(2.0 * n)
    ev_om, V_om = np.linalg.eigh(1.0j * Om)
    U_small = np.real((V_om * np.exp(-0.02j * ev_om)) @ V_om.conj().T)
    rep_near = free_probability_antipodality(A, U_small @ A @ U_small.T)
    assert rep_near.phi_excess_over_classical < 0.0
    assert rep_near.regime != "FREELY_NONCOMMUTING_II1"


def test_complex_hermitian_torch_interop_and_overflow_safety():
    rng = np.random.default_rng(99)
    n = 64
    Z1 = rng.standard_normal((n, n)) + 1.0j * rng.standard_normal((n, n))
    Z2 = rng.standard_normal((n, n)) + 1.0j * rng.standard_normal((n, n))
    H1 = (Z1 + Z1.conj().T) / (2.0 * np.sqrt(n))
    H2 = (Z2 + Z2.conj().T) / (2.0 * np.sqrt(n))

    rep_c = free_probability_antipodality(H1, H2)
    assert isinstance(rep_c, FreeAntipodalityReport)
    assert rep_c.phi_free > 0.88
    assert rep_c.regime == "FREELY_NONCOMMUTING_II1"

    # Huge-scale PSD matrices with normalize="log_spd" and PyTorch tensors (zero overflow!)
    X1 = rng.standard_normal((n, 2 * n))
    X2 = rng.standard_normal((n, 2 * n))
    K1 = 1e6 * (X1 @ X1.T)
    K2 = 1e-4 * (X2 @ X2.T)
    rep_np = free_probability_antipodality(K1, K2, normalize="log_spd")
    rep_pt = free_probability_antipodality(
        torch.tensor(K1, dtype=torch.float64),
        torch.tensor(K2, dtype=torch.float64),
        normalize="log_spd",
    )
    assert np.isfinite(rep_np.phi_free)
    assert abs(rep_np.phi_free - rep_pt.phi_free) < 1e-10
    assert rep_np.regime == "FREELY_NONCOMMUTING_II1"
    parsed = json.loads(json.dumps(rep_np.to_dict()))
    assert parsed["dim"] == n


def test_sink_immunity_vs_linear_cka_saturation():
    """Under a massive rank-1 attention sink, Linear CKA saturates >0.999 while log-SPD Phi_free stays invariant."""
    rng = np.random.default_rng(314)
    n, d = 96, 64
    H_base = rng.standard_normal((n, d))
    Q_tok = _haar_orthogonal(rng, n)
    H_rot = Q_tok @ H_base

    K1_clean = (H_base - H_base.mean(0, keepdims=True)) @ (H_base - H_base.mean(0, keepdims=True)).T / d
    K2_clean = (H_rot - H_rot.mean(0, keepdims=True)) @ (H_rot - H_rot.mean(0, keepdims=True)).T / d
    rep_clean = free_probability_antipodality(K1_clean, K2_clean, normalize="log_spd", log_spd_tau=1e-4)

    u_sink = np.zeros((n, 1))
    u_sink[0, 0] = 1.0
    v_sink = rng.standard_normal((1, d))
    v_sink /= np.linalg.norm(v_sink)
    sink = 1000.0 * (u_sink @ v_sink)

    H1 = H_base + sink
    H2 = H_rot + sink

    cka_sunk = _linear_cka(H1, H2)
    K1 = (H1 - H1.mean(0, keepdims=True)) @ (H1 - H1.mean(0, keepdims=True)).T / d
    K2 = (H2 - H2.mean(0, keepdims=True)) @ (H2 - H2.mean(0, keepdims=True)).T / d
    rep_sunk = free_probability_antipodality(K1, K2, normalize="log_spd", log_spd_tau=1e-4)

    assert cka_sunk > 0.999
    assert rep_sunk.phi_free > 0.85
    assert abs(rep_sunk.phi_free - rep_clean.phi_free) < 0.05
    assert rep_sunk.regime == "FREELY_NONCOMMUTING_II1"


def test_bott_flux_fuzzy_sphere_vs_commuting_flat_geometry():
    tr_vals = []
    for dim in (7, 15, 31):
        Jx, Jy, Jz = fuzzy_sphere_generators(dim)
        rep = bott_flux_obstruction(Jx, Jy, Jz)
        assert isinstance(rep, BottFluxReport)
        assert abs(rep.bott_index - 1.0) < 1e-9
        assert rep.spectral_gap > 0.8
        assert rep.lichnerowicz_curvature_ratio > 0.05
        assert rep.two_projections_trace >= 1.0 - 1e-9
        assert rep.regime == "TOPOLOGICAL_BOTT_MONOPOLE"
        tr_vals.append(rep.two_projections_trace)

        rep_flip = bott_flux_obstruction(Jx, -Jy, Jz)
        assert abs(rep_flip.bott_index + 1.0) < 1e-9

    assert tr_vals[2] > tr_vals[0]

    rng = np.random.default_rng(42)
    pts = rng.standard_normal((15, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    rep_flat = bott_flux_obstruction(
        np.diag(pts[:, 0]), np.diag(pts[:, 1]), np.diag(pts[:, 2]), center=False
    )
    assert abs(rep_flat.bott_index) < 1e-9
    assert rep_flat.lichnerowicz_curvature_ratio < 1e-12
    assert rep_flat.commutator_non_normality < 1e-12
    assert rep_flat.husimi_localization_cost < 1e-12
    assert rep_flat.regime == "FLAT_COMMUTING"
    assert json.loads(json.dumps(rep_flat.to_dict()))["dim"] == 15


def test_layer_stream_free_topology_scan_detects_phase_transition_and_blocks():
    rng = np.random.default_rng(777)
    n, d = 64, 48
    H0 = rng.standard_normal((n, d))
    scale = np.linspace(0.95, 1.05, d)[None, :]
    H1 = H0 * scale
    H2 = H1 * scale
    Q_jump = _haar_orthogonal(rng, n)
    H3 = Q_jump @ H2
    H4 = H3 * scale

    attn_upd = [rng.standard_normal((n, d)) for _ in range(4)]
    mlp_upd = [rng.standard_normal((n, d)) for _ in range(4)]
    W_q = rng.standard_normal((64, d))
    W_k = rng.standard_normal((64, d))

    rep = layer_stream_free_topology_scan(
        {"emb": H0, "l1": H1, "l2": H2, "l3_jump": H3, "l4": H4},
        weight_grams={"qk": (W_q.T @ W_q, W_k.T @ W_k)},
        attn_updates_by_layer={f"b{i}": attn_upd[i] for i in range(4)},
        mlp_updates_by_layer={f"b{i}": mlp_upd[i] for i in range(4)},
        max_tokens=64,
    )
    assert isinstance(rep, LayerStreamFreeTopologyReport)
    assert len(rep.transitions) == 4
    phi_smooth = rep.transitions[0].free_antipodality.phi_free
    phi_jump = rep.transitions[2].free_antipodality.phi_free
    assert phi_jump > 0.85
    assert phi_smooth < 0.25
    assert rep.transitions[2].sra_stein_d_mod > rep.transitions[0].sra_stein_d_mod
    assert rep.peak_laplacian_layer in ("l2", "l3_jump")
    assert "qk" in rep.weight_gram_free
    assert len(rep.attn_vs_mlp_free) == 4
    parsed = json.loads(json.dumps(rep.to_dict()))
    assert len(parsed["transitions"]) == 4


def test_input_validation_errors():
    with pytest.raises(ValueError):
        free_probability_antipodality(np.eye(4), np.eye(5))
    with pytest.raises(ValueError):
        free_probability_antipodality(np.eye(4), np.eye(4), gammas=(-1.0,))
    with pytest.raises(ValueError):
        free_probability_antipodality(np.eye(4), np.eye(4), normalize="invalid")
    with pytest.raises(ValueError):
        bott_flux_obstruction(np.eye(3), np.eye(4), np.eye(3))
    with pytest.raises(ValueError):
        layer_stream_free_topology_scan([np.ones((8, 4))])
    with pytest.raises(ValueError):
        past_future_renyi2_hankel_audit(np.array([[-0.1, 0.5], [0.3, 0.3]]))
    with pytest.raises(ValueError):
        fit_cptp_born_qmps([], rank=2)
    with pytest.raises(ValueError):
        fit_cptp_born_qmps([np.eye(3)], rank=0)


def test_past_future_renyi2_hankel_audit_exact_identities_and_sequences():
    # 1. Exact IID product joint distribution: rank 1, S_2 = 0, d_min = 1
    p_u = np.array([0.2, 0.5, 0.3])
    p_v = np.array([0.1, 0.4, 0.35, 0.15])
    P_iid = np.outer(p_u, p_v)
    rep_iid = past_future_renyi2_hankel_audit(P_iid)
    assert isinstance(rep_iid, PastFutureHankelReport)
    assert rep_iid.numerical_rank == 1
    assert abs(rep_iid.renyi2_entropy) < 1e-12
    assert abs(rep_iid.von_neumann_entropy) < 1e-12
    assert abs(rep_iid.d_min_bond_dim - 1.0) < 1e-12
    assert abs(rep_iid.participation_ratio - 1.0) < 1e-12
    assert abs(rep_iid.purity - 1.0) < 1e-12
    assert rep_iid.regime == "MEMORYLESS_IID"

    # 2. Exact k-state deterministic cycle (period 4): S_2 = log(4), d_min = 4, rank = 4
    seq_cycle4 = np.tile(np.array([0, 1, 2, 3], dtype=np.int64), 200)
    rep_c4 = past_future_renyi2_hankel_audit(seq_cycle4, past_len=2, future_len=2)
    assert rep_c4.numerical_rank == 4
    assert abs(rep_c4.d_min_bond_dim - 4.0) < 1e-2
    assert abs(rep_c4.renyi2_entropy - np.log(4.0)) < 1e-2
    assert abs(rep_c4.effective_vn_bond_dim - 4.0) < 1e-2
    assert rep_c4.past_len == 2 and rep_c4.future_len == 2

    # 3. Exact Even Process (infinite Markov order, finite 2-state hidden automaton):
    # States A (emits 0 -> A with p=0.5, emits 1 -> B with p=0.5) and B (emits 1 -> A with p=1.0).
    # Stationary probs: pi_A = 2/3, pi_B = 1/3.
    # For length-2 pasts/futures, H_amp has exact rank 2 and d_min strictly between 1 and 2!
    rng = np.random.default_rng(2026)
    state = 0
    ev_seq = np.empty(40000, dtype=np.int64)
    for t in range(40000):
        if state == 0:
            if rng.random() < 0.5:
                ev_seq[t] = 0
                state = 0
            else:
                ev_seq[t] = 1
                state = 1
        else:
            ev_seq[t] = 1
            state = 0
    rep_even = past_future_renyi2_hankel_audit(ev_seq, past_len=3, future_len=3)
    assert 1.2 < rep_even.d_min_bond_dim <= 2.05
    assert rep_even.d_min_bond_dim <= rep_even.effective_vn_bond_dim + 1e-12
    assert rep_even.effective_vn_bond_dim <= float(rep_even.numerical_rank) + 1e-12

    # 4. Parity between PyTorch tensor joint matrix, NumPy matrix, string sequences, and JSON output
    P_diag = np.diag([0.5, 0.3, 0.2])
    rep_np = past_future_renyi2_hankel_audit(P_diag)
    rep_pt = past_future_renyi2_hankel_audit(torch.tensor(P_diag, dtype=torch.float64))
    expected_purity = 0.5**2 + 0.3**2 + 0.2**2
    assert abs(rep_np.purity - expected_purity) < 1e-13
    assert abs(rep_np.d_min_bond_dim - 1.0 / expected_purity) < 1e-13
    assert abs(rep_np.renyi2_entropy - np.log(1.0 / expected_purity)) < 1e-13
    assert abs(rep_np.d_min_bond_dim - rep_pt.d_min_bond_dim) < 1e-13

    rep_str = past_future_renyi2_hankel_audit(["ab" * 40, "ab" * 40], past_len=1, future_len=1)
    assert rep_str.numerical_rank == 2
    assert abs(rep_str.d_min_bond_dim - 2.0) < 1e-2
    parsed = json.loads(json.dumps(rep_np.to_dict()))
    assert parsed["numerical_rank"] == 3


def test_fit_cptp_born_qmps_completeness_exact_cycle_and_eliminates_wfa_negativity():
    # 1. Exact 2-state deterministic cycle (0, 1, 0, 1, ...)
    seq_c2 = np.tile(np.array([0, 1], dtype=np.int64), 300)
    H_base, H_syms = build_hankel_symbol_matrices(seq_c2, past_len=1, future_len=1)
    model_c2 = fit_cptp_born_qmps(H_syms, rank=2, eps=1e-10, hankel_base=H_base)
    assert isinstance(model_c2, CPTPBornQMPSModel)
    assert model_c2.cptp_completeness_error < 1e-8
    K_sum = sum(K.T @ K for K in model_c2.kraus_operators.values())
    assert np.allclose(K_sum, np.eye(2), atol=1e-8)

    # Exact transition predictions on alternating cycle
    p01 = model_c2.sequence_probability([0, 1])
    p10 = model_c2.sequence_probability([1, 0])
    p00 = model_c2.sequence_probability([0, 0])
    p11 = model_c2.sequence_probability([1, 1])
    assert abs(p01 - 0.5) < 1e-2
    assert abs(p10 - 0.5) < 1e-2
    assert p00 < 1e-6 and p11 < 1e-6
    probs_init = model_c2.next_symbol_probs()
    assert abs(sum(probs_init.values()) - 1.0) < 1e-7
    phi_after_0, p_step0 = model_c2.step(model_c2.initial_state, 0)
    assert abs(p_step0 - 0.5) < 1e-2
    probs_after_0 = model_c2.next_symbol_probs(phi_after_0)
    assert probs_after_0[1] > 0.99 and probs_after_0[0] < 1e-6

    # 2. Truncated rank-r WFA vs right-polar CPTP Born-QMPS on a sparse 8-state HMM:
    # Truncating an exact rank-8 sparse HMM down to rank 3 causes raw Hankel WFA to produce
    # strictly NEGATIVE probabilities on ~15% of length-4 words, while right-polar CPTP Born-QMPS
    # guarantees strict positivity (0/81 negatives) and exact completeness sum K_a^T K_a = I!
    rng = np.random.default_rng(123)
    n_states = 8
    n_syms = 3
    T_hmm = np.zeros((n_syms, n_states, n_states), dtype=np.float64)
    for s in range(n_states):
        for _ in range(3):
            a = int(rng.integers(0, n_syms))
            nxt = int(rng.integers(0, n_states))
            T_hmm[a, s, nxt] += float(rng.uniform(0.2, 1.0))
        T_hmm[:, s, :] /= float(T_hmm[:, s, :].sum())
    P_tot = T_hmm.sum(axis=0)
    ev_p, V_p = np.linalg.eig(P_tot.T)
    pi = np.abs(np.real(V_p[:, int(np.argmin(np.abs(ev_p - 1.0)))]))
    pi /= float(pi.sum())
    ones = np.ones(n_states, dtype=np.float64)

    # Exact past/future basis over length-2 prefixes and suffixes (3^2 = 9 contexts)
    words = [(a, b) for a in range(n_syms) for b in range(n_syms)]
    P_rows = np.array([pi @ T_hmm[w[0]] @ T_hmm[w[1]] for w in words])  # (9, 8)
    Q_cols = np.column_stack([T_hmm[w[0]] @ T_hmm[w[1]] @ ones for w in words])  # (8, 9)
    H_exact = P_rows @ Q_cols
    H_syms_exact = {a: P_rows @ T_hmm[a] @ Q_cols for a in range(n_syms)}

    # Truncate aggressively from rank 8 -> rank 3!
    qmps = fit_cptp_born_qmps(H_syms_exact, rank=3, eps=1e-10, hankel_base=H_exact)
    assert qmps.cptp_completeness_error < 1e-7
    K_tot = sum(K.T @ K for K in qmps.kraus_operators.values())
    assert np.allclose(K_tot, np.eye(3), atol=1e-7)

    # Score all 3^4 = 81 length-4 strings under raw truncated WFA vs CPTP Born-QMPS
    all_len4 = [(a, b, c, d) for a in range(3) for b in range(3) for c in range(3) for d in range(3)]
    wfa_scores = [qmps.raw_wfa_score(w) for w in all_len4]
    born_probs = [qmps.sequence_probability(w) for w in all_len4]

    # Raw truncated WFA suffers genuine negative probability blowups (12/81 = 14.8% negative!)
    n_wfa_neg = sum(x < -1e-6 for x in wfa_scores)
    assert n_wfa_neg >= 8
    assert min(wfa_scores) < -1e-3
    # CPTP Born-QMPS is STRICTLY nonnegative everywhere (0/81 negative) and sums to 1.0!
    assert min(born_probs) >= 0.0
    assert abs(sum(born_probs) - 1.0) < 1e-6
    parsed = json.loads(json.dumps(qmps.to_dict()))
    assert parsed["rank"] == 3

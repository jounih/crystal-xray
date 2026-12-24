"""Tests for crystal_xray.echo_tomography (1-port, 2-port Schur decoupling, Geronimus horizon, & ESPRIT)."""

from __future__ import annotations

import numpy as np

from crystal_xray import (
    EchoScalingAudit,
    JacobiReconstruction,
    TwoPortEchoReport,
    audit_universal_echo_scaling,
    geronimus_trapped_probability,
    jacobi_moments,
    reconstruct_jacobi_from_moments,
    reconstruct_jacobi_from_time_echo,
    reconstruct_two_port_coupled_jacobi,
)


def test_exact_stieltjes_jacobi_reconstruction_and_unknown_depth_termination() -> None:
    onsite = np.array([4.0, 3.8, 4.3, 3.5, 4.1, 3.9])
    hops = np.array([0.8, 0.65, 0.9, 0.55, 0.72])
    m_2n = jacobi_moments(onsite, hops, n_moments=12)
    rec = reconstruct_jacobi_from_moments(m_2n)
    assert isinstance(rec, JacobiReconstruction)
    assert rec.effective_depth == 6
    assert not rec.certified_termination  # 2n moments alone cannot certify b_5 == 0
    assert np.allclose(rec.onsite, onsite, atol=1e-9)
    assert np.allclose(rec.hops, hops, atol=1e-9)

    # Supplying the (2n+1)-th moment certifies exact chain termination b_5 == 0!
    m_2n1 = jacobi_moments(onsite, hops, n_moments=13)
    rec_cert = reconstruct_jacobi_from_moments(m_2n1)
    assert rec_cert.effective_depth == 6
    assert rec_cert.certified_termination

    # A deeper 7-site chain truncated to 13 moments is NOT falsely certified as terminated!
    m_deep = jacobi_moments(np.append(onsite, 4.2), np.append(hops, 0.6), n_moments=13)
    rec_deep = reconstruct_jacobi_from_moments(m_deep)
    assert rec_deep.effective_depth == 6
    assert not rec_deep.certified_termination


def test_audit_universal_echo_scaling_bond_freeze_and_geronimus_trapping() -> None:
    n = 5
    omega0 = np.full(n, 4.0)
    hops0 = np.full(n - 1, 0.8)
    m_ref = jacobi_moments(omega0, hops0)

    # 1. True universal redshift J(u) = r * J(0) (r = 1.5)
    aud_u = audit_universal_echo_scaling(m_ref, jacobi_moments(1.5 * omega0, 1.5 * hops0))
    assert isinstance(aud_u, EchoScalingAudit)
    assert aud_u.universal_scaling_holds and aud_u.first_break_depth == -1 and aud_u.trapped_probability == 0.0

    # 2. Matched onsite shifts (c = 1) with FROZEN hopping h
    aud_fh = audit_universal_echo_scaling(m_ref, jacobi_moments(1.5 * omega0, hops0))
    assert not aud_fh.universal_scaling_holds and aud_fh.first_break_depth == 0
    assert aud_fh.max_onsite_rel_defect < 1e-6 and aud_fh.max_hop_rel_defect > 0.05

    # 3. Dark battery (Delta = 2.0, h = 0.8 -> exact Tamm 70.56%)
    aud_dark = audit_universal_echo_scaling(m_ref, jacobi_moments(np.array([6.0, 4.0, 4.0, 4.0, 4.0]), hops0))
    assert abs(aud_dark.trapped_probability - 0.7056) < 1e-6

    # 4. General Geronimus loaded-link horizon: h_port = 0.35 < h_bulk = 0.8, Delta = 2.0 -> 89.86% trapping!
    p_gen = geronimus_trapped_probability(2.0, 0.35, 0.8)
    assert 0.89 < p_gen < 0.91
    assert geronimus_trapped_probability(0.5, 0.8, 0.8) == 0.0


def test_two_port_schur_decoupling_and_bypass_leakage_detector() -> None:
    # Two coupled 3-site chains A & B joined by signed bridge h_AB = -0.45
    oa = np.array([2.5, 2.2, 2.8])
    ha = np.array([0.7, 0.6])
    ob = np.array([3.6, 3.1, 3.4])
    hb = np.array([0.5, 0.8])
    h_ab = -0.45

    H = np.zeros((6, 6), dtype=np.float64)
    H[0:3, 0:3] = np.diag(oa) + np.diag(ha, 1) + np.diag(ha, -1)
    H[3:6, 3:6] = np.diag(ob) + np.diag(hb, 1) + np.diag(hb, -1)
    H[0, 3] = H[3, 0] = h_ab

    # Compute only K + 1 = 6 two-by-two moments (max(2*3-1, 2*3-1) = 5!)
    Pi = np.zeros((6, 2), dtype=np.float64)
    Pi[0, 0] = 1.0
    Pi[3, 1] = 1.0
    M = np.zeros((6, 2, 2), dtype=np.float64)
    P = np.eye(6, dtype=np.float64)
    for k in range(6):
        M[k] = Pi.T @ P @ Pi
        P = P @ H

    rep = reconstruct_two_port_coupled_jacobi(M, tol=1e-9)
    assert isinstance(rep, TwoPortEchoReport)
    assert abs(rep.bridge_coupling - h_ab) < 1e-12
    assert rep.bypass_leakage < 1e-11 and rep.first_bypass_order == -1
    assert np.allclose(rep.chain_a.onsite, oa, atol=1e-8)
    assert np.allclose(rep.chain_a.hops, ha, atol=1e-8)
    assert np.allclose(rep.chain_b.onsite, ob, atol=1e-8)
    assert np.allclose(rep.chain_b.hops, hb, atol=1e-8)

    # Now add a hidden multi-hop bypass edge between interior site 1_A and 1_B -> caught at V_3!
    H_leak = H.copy()
    H_leak[1, 4] = H_leak[4, 1] = 0.25
    M_leak = np.zeros((6, 2, 2), dtype=np.float64)
    P = np.eye(6, dtype=np.float64)
    for k in range(6):
        M_leak[k] = Pi.T @ P @ Pi
        P = P @ H_leak
    rep_leak = reconstruct_two_port_coupled_jacobi(M_leak, tol=1e-8)
    assert rep_leak.bypass_leakage > 0.05 and rep_leak.first_bypass_order == 3


def test_reconstruct_jacobi_from_complex_time_echo_esprit() -> None:
    onsite = np.array([1.2, 0.9, 1.5, 1.1, 1.4])
    hops = np.array([0.45, 0.35, 0.50, 0.40])
    J = np.diag(onsite) + np.diag(hops, 1) + np.diag(hops, -1)
    ev, evec = np.linalg.eigh(J)
    t = np.linspace(0.0, 12.0, 49)  # dt = 0.25 (well below Nyquist pi / max|ev|)
    echo = np.exp(-1j * np.outer(t, ev)) @ (evec[0, :] ** 2)

    rec = reconstruct_jacobi_from_time_echo(t, echo, max_sites=7, svd_tol=1e-10)
    assert rec.effective_depth == 5
    assert rec.certified_termination
    assert rec.moment_rel_error < 1e-11
    assert np.allclose(rec.onsite, onsite, atol=1e-9)
    assert np.allclose(rec.hops, hops, atol=1e-9)

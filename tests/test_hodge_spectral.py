"""Tests for Hodge Spectral Concentration, Zero-Tape Symplectic Hodge Waves, and Quench Entanglement."""

from __future__ import annotations

import math

import numpy as np
import torch

from crystal_xray import (
    build_hodge_projectors,
    hodge_rayleigh_concentration,
    predict_parabolic_hodge_regime,
    symplectic_hodge_wave_rollout,
    two_band_quench_entanglement_audit,
    zero_tape_symplectic_hodge_grad,
)


def _torus_7v_complex():
    faces = []
    for i in range(7):
        faces.append((i, (i + 1) % 7, (i + 3) % 7))
        faces.append((i, (i + 3) % 7, (i + 2) % 7))
    edges = [(u, v) for u in range(7) for v in range(u + 1, 7)]
    e_idx = {e: k for k, e in enumerate(edges)}
    B1 = np.zeros((7, 21), dtype=np.float64)
    for k, (u, v) in enumerate(edges):
        B1[u, k] = -1.0
        B1[v, k] = 1.0
    B2 = np.zeros((21, 14), dtype=np.float64)
    for fi, (a, b, c) in enumerate(faces):
        for x, y in [(a, b), (b, c), (c, a)]:
            if x < y:
                B2[e_idx[(x, y)], fi] += 1.0
            else:
                B2[e_idx[(y, x)], fi] -= 1.0
    Ld_raw = B1.T @ B1
    Lu_raw = B2 @ B2.T
    s_dn = float(np.linalg.eigvalsh(Ld_raw)[-1])
    s_up = float(np.linalg.eigvalsh(Lu_raw)[-1])
    return B1, B2, Ld_raw / s_dn, Lu_raw / s_up, s_dn, s_up


def test_hodge_rayleigh_parabolic_concentration_vs_symplectic_conservation():
    B1, B2, Ld, Lu, s_dn, s_up = _torus_7v_complex()
    P_h, P_g, P_c, orth_res = build_hodge_projectors(Ld, Lu)
    assert orth_res < 1e-12

    rng = np.random.default_rng(7)
    raw = rng.standard_normal((21, 3))
    F0 = (
        (P_h @ raw) / np.linalg.norm(P_h @ raw)
        + (P_g @ raw) / np.linalg.norm(P_g @ raw)
        + (P_c @ raw) / np.linalg.norm(P_c @ raw)
    ) / math.sqrt(3.0)

    rep0 = hodge_rayleigh_concentration(F0, Ld, Lu)
    assert rep0.regime == "mixed_multisector"
    assert rep0.sector_dims == (2, 6, 13)
    assert abs(rep0.frac_harmonic - 1.0 / 3.0) < 1e-10

    # Parabolic concentration regimes match exact spectral predictor
    for (w0, w1, w2), expected in [
        ((0.0, -1.0, -1.0), "harmonic_dominated"),
        ((0.0, +1.0, -0.5), "gradient_dominated"),
        ((0.0, -0.5, +1.0), "curl_dominated"),
    ]:
        pred_reg, gap = predict_parabolic_hodge_regime(w0, w1, w2)
        assert pred_reg == expected and gap > 0.5
        G = w0 * np.eye(21) + w1 * Ld + w2 * Lu
        ev, U = np.linalg.eigh(G)
        F_T = (U * np.exp((ev - ev.max()) * 16.0)) @ (U.T @ F0)
        rep_T = hodge_rayleigh_concentration(F_T, Ld, Lu)
        assert rep_T.regime == expected

    # Zero-tape symplectic Hodge wave matches PyTorch autograd to machine precision
    B1_t = torch.from_numpy(B1)
    B2_t = torch.from_numpy(B2)
    q0 = torch.from_numpy(F0[:, 0])
    wv = torch.linspace(0.7, 1.6, 7, dtype=torch.float64)
    wf = torch.linspace(0.8, 1.5, 14, dtype=torch.float64)
    tgt = torch.from_numpy(rng.standard_normal(21))

    zt = zero_tape_symplectic_hodge_grad(
        q0, tgt, B1_t, B2_t, wv, wf, steps=24, dt=0.18, scale_down=s_dn, scale_up=s_up
    )
    wv_ag = wv.clone().requires_grad_(True)
    wf_ag = wf.clone().requires_grad_(True)
    qf, _ = symplectic_hodge_wave_rollout(
        q0, B1_t, B2_t, wv_ag, wf_ag, steps=24, dt=0.18, scale_down=s_dn, scale_up=s_up
    )
    (0.5 * torch.sum((qf - tgt) ** 2)).backward()
    assert zt.reversal_error < 1e-13
    assert float(torch.max(torch.abs(zt.grad_w_v - wv_ag.grad))) < 1e-13
    assert float(torch.max(torch.abs(zt.grad_w_f - wf_ag.grad))) < 1e-13


def _ssh_d(k: np.ndarray, t1: float, t2: float) -> np.ndarray:
    return np.stack([t1 + t2 * np.cos(k), t2 * np.sin(k), np.zeros_like(k)], axis=-1)


def test_two_band_quench_entanglement_and_sharp_loopholes():
    k = np.linspace(-math.pi, math.pi, 512, endpoint=False)

    # 1. Topological quench (w: 0 -> 1) produces gapless bulk zero modes matching Eq. (3)
    rep_topo = two_band_quench_entanglement_audit(_ssh_d(k, 2.0, 1.0), _ssh_d(k, 0.75, 1.0), ell=64, zeta=1.0)
    assert rep_topo.delta_winding == 1
    assert rep_topo.orthogonality_crossings == 2
    assert rep_topo.min_abs_entanglement_energy < 0.12
    assert abs(rep_topo.entropy_per_cell_exact - rep_topo.entropy_per_cell_hydro) < 0.04
    assert not rep_topo.flat_band_frozen
    assert not rep_topo.accidental_gapless_trivial

    # 2. Flat-band loophole (w: 0 -> 1, t1_f = 0 => v_f == 0): bulk entanglement freezes!
    rep_flat = two_band_quench_entanglement_audit(_ssh_d(k, 2.0, 1.0), _ssh_d(k, 0.0, 1.0), ell=48, zeta=1.0)
    assert rep_flat.delta_winding == 1
    assert rep_flat.flat_band_frozen is True
    assert rep_flat.entropy_per_cell_hydro < 1e-10
    assert rep_flat.entropy_per_cell_exact < 0.06

    # 3. Accidental orthogonality inside trivial phase (delta_w == 0 yet 2 crossings => gapless!)
    df = _ssh_d(k, 1.25, 1.0)
    df[:, 1] = -df[:, 1]
    cr, sr = math.cos(1.55), math.sin(1.55)
    df_rot = np.stack([cr * df[:, 0] - sr * df[:, 1], sr * df[:, 0] + cr * df[:, 1], df[:, 2]], axis=-1)
    rep_acc = two_band_quench_entanglement_audit(_ssh_d(k, 1.25, 1.0), df_rot, ell=64, zeta=1.0)
    assert rep_acc.delta_winding == 0
    assert rep_acc.accidental_gapless_trivial is True
    assert rep_acc.min_abs_entanglement_energy < 0.25
    assert rep_acc.entropy_per_cell_exact > 0.30

"""Unit tests for ELPO relational attention geometry, GoodfireNeuronLens, and SurgicalIntervention."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from crystal_xray import (
    GoodfireNeuronLens,
    SurgicalIntervention,
    compute_contrastive_jspace,
    compute_elpo_triangle_curl,
    elpo_attention_geometry,
)


def test_elpo_attention_matrix_pythagorean_split_and_curl_invariance():
    rng = np.random.default_rng(101)
    t = 12
    # Pure symmetric matrix -> skew_frac == 0, curl == 0
    m_raw = rng.normal(size=(t, t))
    m_sym = 0.5 * (m_raw + m_raw.T)
    res_sym = elpo_attention_geometry(m_sym)
    assert abs(res_sym.sym_energy_frac - 1.0) < 1e-12
    assert res_sym.skew_energy_frac < 1e-12
    assert res_sym.mean_triangle_curl < 1e-12
    assert res_sym.recon_rel_error < 1e-13

    # Pure gradient skew matrix A_ij = phi_j - phi_i -> skew_frac == 1, triangle curl == 0!
    phi = rng.normal(size=t)
    a_grad = phi[None, :] - phi[:, None]
    res_grad = elpo_attention_geometry(a_grad)
    assert abs(res_grad.skew_energy_frac - 1.0) < 1e-12
    assert res_grad.max_triangle_curl < 1e-12

    # Cyclic skew attention flow -> strictly nonzero triangle curl!
    a_cyc = np.zeros((4, 4), dtype=np.float64)
    for i in range(4):
        j = (i + 1) % 4
        a_cyc[i, j] = 1.0
        a_cyc[j, i] = -1.0
    # Add 3-cycle (0->1->2->0)
    a_cyc[2, 0] += 1.0
    a_cyc[0, 2] -= 1.0
    res_cyc = elpo_attention_geometry(a_cyc)
    assert res_cyc.max_triangle_curl >= 2.99
    assert abs(res_cyc.sym_energy_frac + res_cyc.skew_energy_frac - 1.0) < 1e-12

    # Multi-head probability attention checks entropy & Gini bounds
    probs = torch.softmax(torch.randn(4, 10, 10), dim=-1)
    res_p = elpo_attention_geometry(probs)
    assert res_p.n_heads == 4
    assert res_p.mean_entropy is not None and 0.0 <= res_p.mean_entropy <= 1.0
    assert res_p.mean_gini is not None and 0.0 <= res_p.mean_gini <= 1.0
    assert abs(res_p.sym_energy_frac + res_p.skew_energy_frac - 1.0) < 1e-12


def test_elpo_weight_space_qk_exact_reconstruction_without_scipy():
    rng = np.random.default_rng(202)
    d_model, d_head = 32, 8
    w_q = rng.normal(size=(d_head, d_model))
    w_k = rng.normal(size=(d_head, d_model))

    elpo = elpo_attention_geometry(w_q, w_k)
    assert elpo.mode == "qk_weights"
    assert elpo.recon_rel_error < 1e-12
    assert abs(elpo.sym_energy_frac + elpo.skew_energy_frac - 1.0) < 1e-12
    assert elpo.n_lines > 0 and elpo.n_planes > 0

    # Verify exact bilinear scoring x^T (W_q^T W_k) y == sym + skew
    x = rng.normal(size=d_model)
    y = rng.normal(size=d_model)
    z = rng.normal(size=d_model)
    tot, s_val, a_val = elpo.score_pair(x, y)
    tot_rev, s_rev, a_rev = elpo.score_pair(y, x)
    direct = float((w_q @ x) @ (w_k @ y))
    assert abs(tot - direct) < 1e-11
    assert abs(s_val - s_rev) < 1e-12
    assert abs(a_val + a_rev) < 1e-12

    # Triangle curl flips sign under orientation reversal (x->y->z->x vs x->z->y->x)
    curl_fwd = compute_elpo_triangle_curl(elpo, x, y, z)
    curl_rev = compute_elpo_triangle_curl(elpo, x, z, y)
    assert abs(curl_fwd + curl_rev) < 1e-12
    assert abs(curl_fwd) > 1e-6
    # Degenerate collinear triangle has exact 0.0 curl
    assert abs(compute_elpo_triangle_curl(elpo, x, 0.5 * (x + y), y)) < 1e-12


def test_goodfire_neuron_lens_isolates_pos_and_double_neg_swiglu_poles():
    torch.manual_seed(303)
    n_tok, d_ff = 128, 32
    gate_a = torch.randn(n_tok, d_ff) * 0.25
    up_a = torch.randn(n_tok, d_ff) * 0.25
    gate_b = torch.randn(n_tok, d_ff) * 0.25
    up_b = torch.randn(n_tok, d_ff) * 0.25

    # Plant neuron 5 in POSITIVE pole (gate > 0, up > 0) for Concept A only
    gate_a[:, 5] = 4.0
    up_a[:, 5] = 3.0
    # Plant neuron 19 in GOODFIRE DOUBLE-NEGATIVE pole (gate < 0, up < 0 -> silu(g)*u > 0) for A only
    gate_a[:, 19] = -1.3  # silu(-1.3) ~ -0.278
    up_a[:, 19] = -25.0   # silu(-1.3) * (-25) ~ +6.95!

    act_a = F.silu(gate_a) * up_a
    act_b = F.silu(gate_b) * up_b

    lens = GoodfireNeuronLens()
    res = lens.analyze_activations(
        act_a, act_b, gate_a=gate_a, up_a=up_a, gate_b=gate_b, up_b=up_b, top_k=2
    )
    assert set(res.top_neurons[:2]) == {5, 19}
    assert res.specificity[5] > 0.90
    assert res.specificity[19] > 0.90
    assert res.regime_mass_pct is not None
    assert abs(sum(res.regime_mass_pct.values()) - 100.0) < 0.2
    assert res.regime_mass_pct["double_neg"] > 20.0
    assert res.top_regime_purity is not None and res.top_regime_purity > 0.99


def test_contrastive_jspace_exact_orthonormality_and_high_snr():
    rng = np.random.default_rng(404)
    d = 24
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    # Target energy concentrated in first 4 axes; contrast energy in axes 4..12
    e_target = np.array([10.0] * 4 + [0.05] * 20)
    e_contrast = np.array([0.05] * 4 + [10.0] * 8 + [0.05] * 12)
    f_t = (q * e_target[None, :]) @ q.T
    f_c = (q * e_contrast[None, :]) @ q.T

    u_j, evals, stats = compute_contrastive_jspace(f_t, f_c, rank=4)
    assert u_j.shape == (d, 4)
    assert stats["orthonormality_max_err"] < 1e-12
    assert stats["target_energy_frac"] > 0.95
    assert stats["contrast_energy_frac"] < 0.01
    assert stats["target_to_contrast_ratio"] > 100.0
    assert evals[0] > evals[4] * 10.0


def test_surgical_intervention_modes_and_strict_reversibility():
    torch.manual_seed(505)

    class ToySwiGLUNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(16, 32, bias=False)
            self.mlp.up_proj = nn.Linear(16, 32, bias=False)
            self.mlp.down_proj = nn.Linear(32, 16, bias=False)
            self.lm_head = nn.Linear(16, 10, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            act = F.silu(self.mlp.gate_proj(x)) * self.mlp.up_proj(x)
            return self.lm_head(x + self.mlp.down_proj(act))

    model = ToySwiGLUNet()
    x = torch.randn(8, 6, 16)
    with torch.no_grad():
        base = model(x)

        for mode, val in [("ablate", 0.0), ("clamp", 5.0), ("steer", 4.0), ("scale", 3.0)]:
            with SurgicalIntervention(
                model, "mlp.down_proj", [0, 3, 7], mode=mode, value=val, hook_point="input"
            ) as surg:
                out = model(x)
                assert surg.interventions_applied == 1
            metrics = SurgicalIntervention.measure_shift(base, out, target_token_id=2)
            assert metrics.max_abs_logit_diff > 1e-3
            assert metrics.kl_divergence > 0.0
            # Exact 0.0 restoration after context exit and zero leftover hooks
            assert len(model.mlp.down_proj._forward_pre_hooks) == 0
            restored = model(x)
            assert float((restored - base).abs().max().item()) == 0.0

        # Verify strict cleanup even when an exception occurs inside the with-block
        with pytest.raises(RuntimeError, match="boom"):
            with SurgicalIntervention(
                model, "mlp.down_proj", [1], mode="ablate", hook_point="input"
            ):
                raise RuntimeError("boom")
        assert len(model.mlp.down_proj._forward_pre_hooks) == 0
        assert float((model(x) - base).abs().max().item()) == 0.0

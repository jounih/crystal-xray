"""Tests for crystal_xray.omission_tomography."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from crystal_xray import (
    OmissionTomographyResult,
    audit_omission_commutativity,
    plan_parallel_layer_pairs,
    scan_module_list_omission,
)


def test_exact_dp_parallel_pair_planner():
    # Costs: picking (0,1)=0.5 and (2,3)=0.5 (total 1.0) beats greedy picking (1,2)=0.4 + (3,4)=0.9 (1.3)
    costs = [0.5, 0.4, 0.5, 0.9]
    chosen, total = plan_parallel_layer_pairs(costs, k_pairs=2)
    assert chosen == [0, 2]
    assert abs(total - 1.0) < 1e-12


def test_linear_matrix_stack_recovers_exact_scrambled_order():
    rng = np.random.default_rng(7)
    n_comp = 6
    d = 12
    # Well-conditioned invertible non-commuting matrices
    mats = [np.eye(d) + 0.12 * rng.normal(size=(d, d)) for _ in range(n_comp)]
    # Make mats[2] and mats[3] act on disjoint subspaces (exact commutation!)
    mats[2] = np.eye(d)
    mats[2][: d // 2, : d // 2] += 0.18 * rng.normal(size=(d // 2, d // 2))
    mats[3] = np.eye(d)
    mats[3][d // 2 :, d // 2 :] += 0.18 * rng.normal(size=(d // 2, d // 2))

    X0 = rng.normal(size=(64, d))

    def eval_omit(omit):
        h = X0.copy()
        for idx, M in enumerate(mats):
            if idx not in omit:
                h = h @ M.T
        return h

    H0 = eval_omit(set())
    H_single = [eval_omit({i}) for i in range(n_comp)]
    H_pairs = {(i, j): eval_omit({i, j}) for i in range(n_comp) for j in range(i + 1, n_comp)}

    res = audit_omission_commutativity(H0, H_single, H_pairs, rank_r=d, ridge=0.0)
    assert isinstance(res, OmissionTomographyResult)
    # Commuting pair (2, 3) has near-zero omission interaction AND near-zero operator commutator
    assert res.interaction_matrix[2, 3] < 1e-10
    assert res.commutator_matrix[2, 3] < 1e-10
    assert res.interaction_matrix[0, 1] > 0.05
    # Every non-commuting pair has exact causal direction recovered
    pos = {layer: idx for idx, layer in enumerate(res.recovered_order)}
    for i in range(n_comp):
        for j in range(i + 1, n_comp):
            if (i, j) != (2, 3):
                assert pos[i] < pos[j]
    best1, _ = res.plan_parallel_pairs(1, metric="interaction")
    assert best1 == [2]


def test_scan_module_list_omission_pytorch_fast_2L():
    torch.manual_seed(11)
    d = 16
    layers = nn.ModuleList()
    for ell in range(6):
        w1 = nn.Linear(d, d, bias=False)
        w2 = nn.Linear(d, d, bias=False)
        nn.init.normal_(w1.weight, std=0.25)
        nn.init.normal_(w2.weight, std=0.25)
        if ell == 2:
            with torch.no_grad():
                w1.weight[:, d // 2 :] = 0.0
                w2.weight[d // 2 :, :] = 0.0
        elif ell == 3:
            with torch.no_grad():
                w1.weight[:, : d // 2] = 0.0
                w2.weight[: d // 2, :] = 0.0

        class ResBlk(nn.Module):
            def __init__(self, a, b):
                super().__init__()
                self.a, self.b = a, b

            def forward(self, x):
                return x + 0.35 * self.b(torch.nn.functional.silu(self.a(x)))

        layers.append(ResBlk(w1, w2))

    x0 = torch.randn(48, d)

    def fwd():
        h = x0
        with torch.no_grad():
            for blk in layers:
                h = blk(h)
        return h

    res = scan_module_list_omission(fwd, layers, adjacent_only=True, rank_r=12, ridge=1e-4)
    best1, cost = res.plan_parallel_pairs(1, metric="interaction")
    assert best1 == [2]
    assert cost < 0.25 * res.interaction_matrix[0, 1]


def test_audit_higher_order_synergy_body_orders_and_zero_3way_detection():
    from crystal_xray import HigherOrderSynergyReport, audit_higher_order_synergy

    def eval_circuit(fn, n: int):
        h0 = fn(tuple(1 for _ in range(n)))
        h_all = fn(tuple(0 for _ in range(n)))
        h_s = [fn(tuple(0 if k == i else 1 for k in range(n))) for i in range(n)]
        h_p = {
            (i, j): fn(tuple(0 if k in (i, j) else 1 for k in range(n)))
            for i in range(n)
            for j in range(i + 1, n)
        }
        return audit_higher_order_synergy(h0, h_all, h_s, h_p)

    # 1. Pure 1-body additive: k_eff = 1, zero bonds, zero >=3-body residual
    r_add = eval_circuit(lambda x: x[0] + 2.0 * x[1] + 3.0 * x[2], 3)
    assert isinstance(r_add, HigherOrderSynergyReport)
    assert abs(r_add.effective_body_order - 1.0) < 1e-12
    assert r_add.higher_order_residual_ratio < 1e-12
    assert not r_add.has_higher_order_synergy
    assert r_add.cooperative_pair_count == 0 and r_add.redundant_pair_count == 0

    # 2. Pure 2-body cooperative AND (pairwise Hamiltonian): k_eff = 2 (Codex sum d_i = 2*Delta!), +bonds, R_ge3 = 0
    r_and2 = eval_circuit(lambda x: x[0] * x[1] + x[0] * x[2] + x[1] * x[2], 3)
    assert abs(r_and2.effective_body_order - 2.0) < 1e-12
    assert r_and2.higher_order_residual_ratio < 1e-12
    assert not r_and2.has_higher_order_synergy
    assert r_and2.cooperative_pair_count == 3 and r_and2.redundant_pair_count == 0

    # 3. Pure 2-body Hydra backup (OR gate): k_eff = 0 (invisible to single ablations!), negative bonds, R_ge3 = 0
    r_hydra = eval_circuit(lambda x: x[0] + x[1] - x[0] * x[1], 2)
    assert abs(r_hydra.effective_body_order - 0.0) < 1e-12
    assert r_hydra.signed_bond_matrix[0, 1] < -0.99
    assert r_hydra.higher_order_residual_ratio < 1e-12
    assert not r_hydra.has_higher_order_synergy
    assert r_hydra.cooperative_pair_count == 0 and r_hydra.redundant_pair_count == 1

    # 4. 3-body private clock (x0 * x1 * x2) & 3-body XOR: R_ge3 > 0 caught with ZERO 3-way passes!
    r_clk3 = eval_circuit(lambda x: x[0] * x[1] * x[2], 3)
    assert abs(r_clk3.effective_body_order - 3.0) < 1e-12
    assert abs(r_clk3.higher_order_residual_ratio - 1.0) < 1e-12
    assert r_clk3.has_higher_order_synergy

    r_xor3 = eval_circuit(lambda x: float((x[0] + x[1] + x[2]) % 2), 3)
    assert abs(r_xor3.higher_order_residual_ratio - 4.0) < 1e-12
    assert r_xor3.has_higher_order_synergy

    # 5. Vector-valued 4-component neural endpoint: exact zero residual for arbitrary 1+2-body, nonzero when 3-body added
    rng = np.random.default_rng(1692)
    c1 = [rng.standard_normal((16, 8)) for _ in range(4)]
    c2 = {(i, j): rng.standard_normal((16, 8)) for i in range(4) for j in range(i + 1, 4)}
    c3 = rng.standard_normal((16, 8))

    def vec_2body(x):
        out = sum(x[i] * c1[i] for i in range(4))
        for (i, j), m in c2.items():
            out = out + (x[i] * x[j]) * m
        return out

    def vec_3body(x):
        return vec_2body(x) + (x[0] * x[1] * x[2]) * c3

    rv2 = eval_circuit(vec_2body, 4)
    rv3 = eval_circuit(vec_3body, 4)
    assert rv2.higher_order_residual_ratio < 1e-12 and not rv2.has_higher_order_synergy
    assert rv3.higher_order_residual_ratio > 0.1 and rv3.has_higher_order_synergy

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

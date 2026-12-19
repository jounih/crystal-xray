"""Unit and integration tests for crystal_xray.active_coordinates."""

from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn as nn

from crystal_xray import (
    ActiveTropicalChartDiscoverer,
    BasisRecoveryResult,
    ChartDiscoveryResult,
    NeuralAlgorithmChart,
    discover_neural_algorithm_chart,
    evaluate_basis_alignment,
    recover_hidden_basis,
)


def _make_scrambled_basis(d: int, seed: int, cond_target: float = 4.0) -> np.ndarray:
    """Create a well-conditioned non-orthogonal invertible matrix A in GL_d(R)."""
    rng = np.random.default_rng(seed)
    Q1, _ = np.linalg.qr(rng.normal(size=(d, d)))
    Q2, _ = np.linalg.qr(rng.normal(size=(d, d)))
    sv = np.geomspace(1.0, 1.0 / cond_target, d)
    A = (Q1 * sv[None, :]) @ Q2.T
    # Row-normalize so each hidden coordinate has unit norm
    A = A / np.linalg.norm(A, axis=1, keepdims=True)
    return A


def _make_imbalanced_max_affine(d: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    A = _make_scrambled_basis(d, seed=seed + 101, cond_target=3.5)
    n_dom = d // 2
    weights = np.concatenate(
        [
            rng.uniform(1.4, 1.6, size=n_dom),
            rng.uniform(0.65, 0.80, size=d - n_dom),
        ]
    )
    biases = np.concatenate(
        [
            rng.uniform(0.2, 0.4, size=n_dom),
            rng.uniform(-0.7, -0.4, size=d - n_dom),
        ]
    )
    V = weights[:, None] * A

    def f(X: np.ndarray) -> np.ndarray:
        X2 = np.atleast_2d(X)
        scores = X2 @ V.T + biases[None, :]
        vals = np.max(scores, axis=1)
        return float(vals[0]) if np.asarray(X).ndim == 1 else vals

    def grad(X: np.ndarray) -> np.ndarray:
        X2 = np.atleast_2d(X)
        scores = X2 @ V.T + biases[None, :]
        idx = np.argmax(scores, axis=1)
        G = V[idx]
        return G[0] if np.asarray(X).ndim == 1 else G

    return f, grad, A, V, biases


def test_active_beats_passive_on_imbalanced_max_affine_and_fd_oracle():
    d = 12
    f, grad, A, _, _ = _make_imbalanced_max_affine(d, seed=11)

    disc_active = ActiveTropicalChartDiscoverer(
        input_dim=d,
        probe_scales=(1.0, 2.5, 4.0),
        input_scale=np.sqrt(d),
        seed=7,
    ).discover(f, grad_fn=grad, max_queries=140, strategy="active_orthogonal")

    disc_passive = ActiveTropicalChartDiscoverer(
        input_dim=d,
        probe_scales=(1.0, 2.5, 4.0),
        input_scale=np.sqrt(d),
        seed=7,
    ).discover(f, grad_fn=grad, max_queries=140, strategy="passive_random")

    basis_active = recover_hidden_basis(disc_active, ground_truth_basis=A)
    basis_passive = recover_hidden_basis(disc_passive, ground_truth_basis=A)

    assert isinstance(disc_active, ChartDiscoveryResult)
    assert isinstance(basis_active, BasisRecoveryResult)
    assert disc_active.diagnostics.is_polytopal is True
    assert disc_active.diagnostics.regime == "piecewise_linear"
    assert disc_active.n_branches == d
    assert basis_active.permutation_cosine_match is not None
    assert basis_active.permutation_cosine_match > 0.999
    assert basis_active.mean_principal_angle_deg < 0.5
    assert disc_active.n_branches > disc_passive.n_branches

    # Pure finite-difference oracle (grad_fn=None) must also recover all branches cleanly
    disc_fd = ActiveTropicalChartDiscoverer(
        input_dim=8,
        probe_scales=(1.0, 2.5, 4.0),
        input_scale=np.sqrt(8),
        seed=3,
    ).discover(
        _make_imbalanced_max_affine(8, seed=19)[0],
        grad_fn=None,
        max_queries=110,
        strategy="active_orthogonal",
    )
    assert disc_fd.n_branches == 8
    assert disc_fd.diagnostics.is_polytopal is True


def test_smooth_non_polytopal_quadratic_is_honestly_rejected():
    d = 12
    A = _make_scrambled_basis(d, seed=55, cond_target=2.0)
    M = A.T @ A

    def quad(X: np.ndarray) -> np.ndarray:
        X2 = np.atleast_2d(X)
        vals = np.sum((X2 @ M) * X2, axis=1)
        return float(vals[0]) if np.asarray(X).ndim == 1 else vals

    def quad_grad(X: np.ndarray) -> np.ndarray:
        X2 = np.atleast_2d(X)
        G = 2.0 * (X2 @ M)
        return G[0] if np.asarray(X).ndim == 1 else G

    res = ActiveTropicalChartDiscoverer(
        input_dim=d,
        input_scale=np.sqrt(d),
        seed=5,
    ).discover(quad, grad_fn=quad_grad, max_queries=96, strategy="active_orthogonal")

    assert res.diagnostics.is_polytopal is False
    assert res.diagnostics.regime == "smooth_non_polytopal"
    assert res.diagnostics.median_curvature > 0.5
    assert res.n_branches == 0
    basis = recover_hidden_basis(res, ground_truth_basis=A)
    assert basis.method == "non_polytopal_null"
    assert basis.basis_rows.shape == (0, d)


def test_shift_chain_krylov_recovers_scrambled_asymmetric_tropical_shift():
    d = 8
    A = _make_scrambled_basis(d, seed=29, cond_target=3.0)
    A_inv = np.linalg.inv(A)
    rng = np.random.default_rng(31)
    w = np.concatenate([rng.uniform(1.4, 1.7, d // 2), rng.uniform(0.6, 0.8, d - d // 2)])
    b = np.concatenate([rng.uniform(0.1, 0.3, d // 2), rng.uniform(-0.6, -0.3, d - d // 2)])

    def F(X: np.ndarray) -> np.ndarray:
        X2 = np.atleast_2d(X)
        Y = X2 @ A.T
        Y_next = np.empty_like(Y)
        Y_next[:, :-1] = Y[:, 1:]
        scores = Y * w[None, :] + b[None, :]
        Y_next[:, -1] = -0.35 * Y[:, 0] + np.max(scores, axis=1)
        out = Y_next @ A_inv.T
        return out[0] if np.asarray(X).ndim == 1 else out

    def J(X: np.ndarray) -> np.ndarray:
        X2 = np.atleast_2d(X)
        Y = X2 @ A.T
        idx = np.argmax(Y * w[None, :] + b[None, :], axis=1)
        S_base = np.zeros((d, d), dtype=np.float64)
        for i in range(d - 1):
            S_base[i, i + 1] = 1.0
        S_base[d - 1, 0] = -0.35
        jacs = np.empty((X2.shape[0], d, d), dtype=np.float64)
        for m in range(X2.shape[0]):
            M_loc = S_base.copy()
            M_loc[d - 1, idx[m]] += w[idx[m]]
            jacs[m] = A_inv @ M_loc @ A
        return jacs[0] if np.asarray(X).ndim == 1 else jacs

    res = ActiveTropicalChartDiscoverer(
        input_dim=d,
        probe_scales=(1.0, 2.5, 4.0),
        input_scale=np.sqrt(d),
        seed=13,
    ).discover(F, grad_fn=J, max_queries=120, strategy="active_orthogonal")

    gt_edges = [(i, i + 1) for i in range(d - 1)]
    basis = recover_hidden_basis(res, ground_truth_basis=A, ground_truth_edges=gt_edges)

    assert res.n_branches == d
    assert basis.method == "shift_chain_krylov"
    assert basis.permutation_cosine_match is not None and basis.permutation_cosine_match > 0.999
    assert basis.mean_principal_angle_deg < 0.5
    assert basis.graph_edge_f1 == 1.0


def test_coupled_threshold_oscillator_duality_recovers_basis_and_ring_graph():
    d = 8
    A = _make_scrambled_basis(d, seed=71, cond_target=2.5)
    A_inv = np.linalg.inv(A)
    alpha = np.linspace(0.7, 0.95, d)
    beta = np.full(d, 0.85)
    theta = np.concatenate([np.full(d // 2, 0.4), np.full(d - d // 2, 2.6)])

    def F(X: np.ndarray) -> np.ndarray:
        X2 = np.atleast_2d(X)
        Y = X2 @ A.T
        Y_next = np.empty_like(Y)
        for i in range(d):
            src = (i + 1) % d
            Y_next[:, i] = alpha[i] * Y[:, i] + beta[i] * np.maximum(0.0, Y[:, src] - theta[src])
        out = Y_next @ A_inv.T
        return out[0] if np.asarray(X).ndim == 1 else out

    def J(X: np.ndarray) -> np.ndarray:
        X2 = np.atleast_2d(X)
        Y = X2 @ A.T
        jacs = np.empty((X2.shape[0], d, d), dtype=np.float64)
        for m in range(X2.shape[0]):
            M_loc = np.diag(alpha)
            for i in range(d):
                src = (i + 1) % d
                if Y[m, src] > theta[src]:
                    M_loc[i, src] += beta[i]
            jacs[m] = A_inv @ M_loc @ A
        return jacs[0] if np.asarray(X).ndim == 1 else jacs

    res = ActiveTropicalChartDiscoverer(
        input_dim=d,
        probe_scales=(1.2, 2.5, 4.5),
        input_scale=np.sqrt(d),
        rel_tol=0.04,
        cosine_threshold=0.995,
        seed=9,
    ).discover(F, grad_fn=J, max_queries=160, strategy="active_orthogonal")

    gt_edges = [((i + 1) % d, i) for i in range(d)]
    basis = recover_hidden_basis(res, ground_truth_basis=A, ground_truth_edges=gt_edges)

    assert basis.method == "jacobian_jump_duality"
    assert basis.permutation_cosine_match is not None and basis.permutation_cosine_match > 0.98
    assert basis.graph_edge_f1 is not None and basis.graph_edge_f1 >= 0.90


def test_discover_neural_algorithm_chart_black_box_pytorch_relu_model():
    torch.manual_seed(0)
    d = 8
    f, _, A, V, b = _make_imbalanced_max_affine(d, seed=23)

    # Exact black-box PyTorch MaxOut / Tropical module (zero weight inspection by discoverer)
    class TropicalMaxModule(nn.Module):
        def __init__(self, W_init: np.ndarray, b_init: np.ndarray) -> None:
            super().__init__()
            self.lin = nn.Linear(W_init.shape[1], W_init.shape[0])
            with torch.no_grad():
                self.lin.weight.copy_(torch.tensor(W_init, dtype=torch.float32))
                self.lin.bias.copy_(torch.tensor(b_init, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x).max(dim=-1).values

    model = TropicalMaxModule(V, b)
    chart = discover_neural_algorithm_chart(
        model,
        input_dim=d,
        max_queries=120,
        probe_scales=(1.0, 2.2, 3.8),
        ground_truth_basis=A,
        model_name="ExactTropicalNet",
        seed=17,
    )

    assert isinstance(chart, NeuralAlgorithmChart)
    assert chart.discovery.n_branches == d
    assert chart.basis.permutation_cosine_match is not None
    assert chart.basis.permutation_cosine_match > 0.999
    assert "ExactTropicalNet" in chart.summary()
    assert "# Active Algorithm Chart: `ExactTropicalNet`" in chart.to_markdown()
    parsed = json.loads(json.dumps(chart.to_dict()))
    assert parsed["discovery"]["n_branches"] == d


def test_evaluate_basis_alignment_exact_and_rank_deficient():
    A = _make_scrambled_basis(6, seed=4)
    # Permuted & sign-flipped exact match
    perm = [3, 0, 5, 1, 4, 2]
    signs = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])[:, None]
    R = signs * A[perm]
    exact = evaluate_basis_alignment(R, A)
    assert exact["permutation_cosine_match"] > 0.999999
    assert exact["max_principal_angle_deg"] < 1e-4

    # Half-rank recovery should honestly reflect missing rows
    partial = evaluate_basis_alignment(R[:3], A)
    assert abs(partial["matched_row_fraction_90"] - 0.5) < 1e-6
    assert partial["mean_principal_angle_deg"] > 40.0

"""Metric Similarity Analysis (MSA) on Riemannian and Statistical Manifolds.

Implements intrinsic pullback-metric similarity (`arXiv:2603.28764v2`) alongside
extrinsic CKA/Procrustes divergence diagnostics and chiral phase-holonomy audits:

1. **Spectral Ratio pseudodistance** (``spectral_ratio_distance``,
   ``hilbert_projective_distance``, ``msa_similarity``):
   compares local symmetric positive definite pullback metrics ``G(p) = J(p)^T J(p)``
   via ``d_SR(G1, G2) = 1 - sqrt(lambda_min / lambda_max) = 1 - exp(-d_H / 2)``,
   which is strictly invariant to ambient orthogonal rotations, uniform rescaling,
   and invertible tangent-space reparametrizations.
2. **Pullback metric estimators** (``pullback_metric_from_jacobian``,
   ``estimate_trajectory_pullback_metrics``):
   builds local SPD metrics either from exact Jacobians or directly from black-box
   ordered trajectories / local tangent stencils.
3. **Intrinsic-vs-extrinsic diagnostics** (``compare_intrinsic_vs_extrinsic_geometry``):
   surfaces both isometric folds (high MSA, low CKA) and anisotropic tangent/rank
   collapses (high CKA, low MSA).
4. **Chiral phase complement** (``bargmann_three_hop_phase``,
   ``audit_msa_chiral_blindspot``):
   pairs symmetric Riemannian MSA with signed 3-hop Bargmann phase holonomy
   ``Im(u12 u23 u31)`` to catch chiral orientation flips invisible to real metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
from scipy.linalg import cho_factor, eigh, solve_triangular


@dataclass(frozen=True)
class MSAResult:
    """Summary of Metric Similarity Analysis across a set of manifold points."""

    mean_distance: float
    mean_similarity: float
    median_similarity: float
    max_distance: float
    mean_hilbert_distance: float
    mean_cond_ratio: float
    n_points: int
    tangent_dim: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mean_distance": float(self.mean_distance),
            "mean_similarity": float(self.mean_similarity),
            "median_similarity": float(self.median_similarity),
            "max_distance": float(self.max_distance),
            "mean_hilbert_distance": float(self.mean_hilbert_distance),
            "mean_cond_ratio": float(self.mean_cond_ratio),
            "n_points": int(self.n_points),
            "tangent_dim": int(self.tangent_dim),
        }


@dataclass(frozen=True)
class IntrinsicExtrinsicReport:
    """Side-by-side comparison of intrinsic MSA against extrinsic linear CKA."""

    msa: MSAResult
    linear_cka: float
    msa_minus_cka: float
    regime: str  # "aligned" | "isometric_fold" | "tangent_collapse"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "msa": self.msa.to_dict(),
            "linear_cka": float(self.linear_cka),
            "msa_minus_cka": float(self.msa_minus_cka),
            "regime": self.regime,
        }


def _symmetrize_spd(G: np.ndarray, reg: float = 0.0) -> np.ndarray:
    Gs = 0.5 * (np.asarray(G, dtype=np.float64) + np.asarray(G, dtype=np.float64).T)
    if reg > 0.0:
        tr = max(float(np.trace(Gs)) / max(Gs.shape[0], 1), 1e-12)
        Gs = Gs + (reg * tr) * np.eye(Gs.shape[0], dtype=np.float64)
    return Gs


def generalized_metric_eigenvalues(
    G1: np.ndarray,
    G2: np.ndarray,
    *,
    reg: float = 0.0,
) -> np.ndarray:
    """Compute ascending generalized eigenvalues ``lambda_i`` of ``G1 v = lambda G2 v``."""
    A = _symmetrize_spd(G1, reg=reg)
    B = _symmetrize_spd(G2, reg=reg)
    if A.ndim != 2 or A.shape != B.shape or A.shape[0] != A.shape[1]:
        raise ValueError(f"Expected matching square SPD matrices, got {A.shape} and {B.shape}")
    # Symmetric Cholesky congruence L^{-1} A L^{-T} preserves exact symmetry & accuracy
    L, _ = cho_factor(B, lower=True, check_finite=False)
    Z = solve_triangular(L, A, lower=True, check_finite=False)
    M = solve_triangular(L, Z.T, lower=True, check_finite=False).T
    M = 0.5 * (M + M.T)
    eigs = eigh(M, eigvals_only=True, check_finite=False)
    return np.maximum(eigs, 1e-30)


def hilbert_projective_distance(G1: np.ndarray, G2: np.ndarray, *, reg: float = 0.0) -> float:
    """Hilbert projective metric ``d_H(G1, G2) = log(lambda_max / lambda_min)`` on SPD matrices."""
    eigs = generalized_metric_eigenvalues(G1, G2, reg=reg)
    ratio = float(eigs[-1] / eigs[0])
    return float(np.log(max(ratio, 1.0)))


def spectral_ratio_distance(G1: np.ndarray, G2: np.ndarray, *, reg: float = 0.0) -> float:
    """Bounded Spectral Ratio pseudodistance ``d_SR(G1, G2) = 1 - sqrt(lambda_min / lambda_max)``."""
    eigs = generalized_metric_eigenvalues(G1, G2, reg=reg)
    ratio = min(float(eigs[0] / eigs[-1]), 1.0)
    return float(max(0.0, 1.0 - np.sqrt(max(ratio, 0.0))))


def pullback_metric_from_jacobian(J: np.ndarray, *, reg: float = 0.0) -> np.ndarray:
    """Return local pullback metric ``G = J^T J`` from Jacobian ``J`` of shape ``(..., D, m)``."""
    Jf = np.asarray(J, dtype=np.float64)
    G = np.einsum("...di,...dj->...ij", Jf, Jf)
    if reg > 0.0:
        m = G.shape[-1]
        eye = np.eye(m, dtype=np.float64)
        tr = np.maximum(np.trace(G, axis1=-2, axis2=-1) / max(m, 1), 1e-12)
        G = G + (reg * tr)[..., None, None] * eye
    return G


def msa_similarity(
    G1_batch: np.ndarray,
    G2_batch: np.ndarray,
    *,
    reg: float = 0.0,
) -> MSAResult:
    """Evaluate integrated Metric Similarity Analysis over a batch ``(N, m, m)`` of SPD metrics."""
    G1 = np.asarray(G1_batch, dtype=np.float64)
    G2 = np.asarray(G2_batch, dtype=np.float64)
    if G1.ndim == 2:
        G1 = G1[None, :, :]
        G2 = G2[None, :, :]
    if G1.shape != G2.shape or G1.ndim != 3 or G1.shape[1] != G1.shape[2]:
        raise ValueError(f"Expected matching (N, m, m) metric batches, got {G1.shape} and {G2.shape}")

    n_pts, m, _ = G1.shape
    dists = np.empty(n_pts, dtype=np.float64)
    hilbs = np.empty(n_pts, dtype=np.float64)
    conds = np.empty(n_pts, dtype=np.float64)
    for i in range(n_pts):
        eigs = generalized_metric_eigenvalues(G1[i], G2[i], reg=reg)
        ratio = max(float(eigs[-1] / eigs[0]), 1.0)
        conds[i] = ratio
        hilbs[i] = float(np.log(ratio))
        dists[i] = float(max(0.0, 1.0 - np.sqrt(1.0 / ratio)))

    sims = 1.0 - dists
    return MSAResult(
        mean_distance=float(np.mean(dists)),
        mean_similarity=float(np.mean(sims)),
        median_similarity=float(np.median(sims)),
        max_distance=float(np.max(dists)),
        mean_hilbert_distance=float(np.mean(hilbs)),
        mean_cond_ratio=float(np.mean(conds)),
        n_points=n_pts,
        tangent_dim=m,
    )


def estimate_trajectory_pullback_metrics(
    X: np.ndarray,
    *,
    lags: Tuple[int, ...] = (1, 2, 4),
    reg: float = 1e-6,
) -> np.ndarray:
    """Estimate local multi-scale temporal pullback metrics ``(N_valid, m, m)`` from a trajectory ``(T, D)``.

    Each local tangent column at time ``t`` is the finite difference ``(X[t + s] - X[t]) / s``
    across ``s in lags``, yielding an ``(m, m)`` SPD pullback metric ``J(t)^T J(t)`` invariant
    to ambient state-space rotations and global phase offsets.
    """
    Xf = np.asarray(X, dtype=np.float64)
    if Xf.ndim != 2:
        raise ValueError(f"Expected 2D trajectory (T, D), got {Xf.shape}")
    T, D = Xf.shape
    max_lag = max(lags)
    if T <= max_lag:
        raise ValueError(f"Trajectory length T={T} must exceed max lag {max_lag}")
    n_valid = T - max_lag
    m = len(lags)
    J = np.empty((n_valid, D, m), dtype=np.float64)
    for col, s in enumerate(lags):
        J[:, :, col] = (Xf[s : s + n_valid] - Xf[:n_valid]) / float(s)
    return pullback_metric_from_jacobian(J, reg=reg)


def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = np.asarray(X, dtype=np.float64)
    Yc = np.asarray(Y, dtype=np.float64)
    Xc = Xc - np.mean(Xc, axis=0, keepdims=True)
    Yc = Yc - np.mean(Yc, axis=0, keepdims=True)
    hsic_xy = float(np.sum((Xc.T @ Yc) ** 2))
    hsic_xx = float(np.sum((Xc.T @ Xc) ** 2))
    hsic_yy = float(np.sum((Yc.T @ Yc) ** 2))
    denom = float(np.sqrt(max(hsic_xx * hsic_yy, 1e-30)))
    return float(np.clip(hsic_xy / denom, 0.0, 1.0))


def compare_intrinsic_vs_extrinsic_geometry(
    X1: np.ndarray,
    X2: np.ndarray,
    G1_batch: np.ndarray,
    G2_batch: np.ndarray,
    *,
    reg: float = 0.0,
    gap_threshold: float = 0.20,
) -> IntrinsicExtrinsicReport:
    """Compare intrinsic MSA against extrinsic linear CKA and classify geometric divergence."""
    msa_res = msa_similarity(G1_batch, G2_batch, reg=reg)
    cka = _linear_cka(X1, X2)
    diff = msa_res.mean_similarity - cka
    if diff >= gap_threshold:
        regime = "isometric_fold"
    elif diff <= -gap_threshold:
        regime = "tangent_collapse"
    else:
        regime = "aligned"
    return IntrinsicExtrinsicReport(
        msa=msa_res,
        linear_cka=cka,
        msa_minus_cka=diff,
        regime=regime,
    )


def bargmann_three_hop_phase(z1: np.ndarray, z2: np.ndarray, z3: np.ndarray) -> float:
    """Signed 3-hop Bargmann invariant ``Im(<z1,z2><z2,z3><z3,z1>)`` for complex states."""
    v1 = np.asarray(z1, dtype=np.complex128).ravel()
    v2 = np.asarray(z2, dtype=np.complex128).ravel()
    v3 = np.asarray(z3, dtype=np.complex128).ravel()
    v1 = v1 / max(float(np.linalg.norm(v1)), 1e-30)
    v2 = v2 / max(float(np.linalg.norm(v2)), 1e-30)
    v3 = v3 / max(float(np.linalg.norm(v3)), 1e-30)
    triple = np.vdot(v1, v2) * np.vdot(v2, v3) * np.vdot(v3, v1)
    return float(np.imag(triple))


def audit_msa_chiral_blindspot(
    Z_plus: np.ndarray,
    Z_minus: np.ndarray,
    J_plus: np.ndarray,
    J_minus: np.ndarray,
    *,
    reg: float = 0.0,
) -> Dict[str, float]:
    """Audit real symmetric MSA alongside signed 3-hop Bargmann phase holonomy.

    Complex conjugation / chiral reflection preserves the real pullback metric
    ``Re(J^* J)`` identically (`d_SR == 0`), whereas the 3-hop Bargmann phase
    flips sign and separates chiral twins cleanly.
    """
    G1 = np.real(np.einsum("...di,...dj->...ij", np.conj(J_plus), J_plus))
    G2 = np.real(np.einsum("...di,...dj->...ij", np.conj(J_minus), J_minus))
    msa_res = msa_similarity(G1, G2, reg=reg)
    b_plus = bargmann_three_hop_phase(Z_plus[0], Z_plus[1], Z_plus[2])
    b_minus = bargmann_three_hop_phase(Z_minus[0], Z_minus[1], Z_minus[2])
    return {
        "msa_distance": msa_res.mean_distance,
        "msa_similarity": msa_res.mean_similarity,
        "bargmann_plus": b_plus,
        "bargmann_minus": b_minus,
        "bargmann_separation": abs(b_plus - b_minus),
    }


__all__ = [
    "IntrinsicExtrinsicReport",
    "MSAResult",
    "audit_msa_chiral_blindspot",
    "bargmann_three_hop_phase",
    "compare_intrinsic_vs_extrinsic_geometry",
    "estimate_trajectory_pullback_metrics",
    "generalized_metric_eigenvalues",
    "hilbert_projective_distance",
    "msa_similarity",
    "pullback_metric_from_jacobian",
    "spectral_ratio_distance",
]

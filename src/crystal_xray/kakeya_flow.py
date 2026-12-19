"""Kakeya maximal flow-crowding & 3D superharmonic potential diagnostics.

Measures multi-layer representation crowding across trajectory tensors ``(T, N, d)``
using two primitives from the quaternionic Monge-Ampere proof of the Kakeya
maximal conjecture:

1. **Exact 3D superharmonic potential** ``F(t, w1, w2)`` for 1D-projected ray
   bundles ``x(t) = b + t v``, which satisfies ``Delta F <= 0`` on ``R^3`` and
   bounds slice ``L^2`` crowding up to ``log(2/delta)``.
2. **Kakeya ``L^q`` slice-vs-average crowding ratio** with the critical exponent
   ``q = d_eff / (d_eff - 1)``, comparing actual layer-by-layer trajectory
   crowding against a matched linear-flow reference ``h_lin(t) = b + t v`` to
   flag nonlinear feature collapse (attention sinks / funnel crowding).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class KakeyaFlowReport:
    """Summary of multi-slice Kakeya crowding and superharmonicity on a trajectory."""

    n_slices: int
    n_samples: int
    ambient_dim: int
    effective_dim: float
    kakeya_exponent_q: float
    delta: float
    slice_crowding: Tuple[float, ...]
    mean_crowding: float
    min_crowding: float
    max_crowding: float
    kakeya_avg_to_min_ratio: float
    effective_density_avg_to_min: float
    linear_ref_avg_to_min_ratio: float
    nonlinear_funnel_excess: float
    superharmonic_F_center: float
    superharmonic_laplacian: float
    superharmonic_holds: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_slices": self.n_slices,
            "n_samples": self.n_samples,
            "ambient_dim": self.ambient_dim,
            "effective_dim": float(self.effective_dim),
            "kakeya_exponent_q": float(self.kakeya_exponent_q),
            "delta": float(self.delta),
            "mean_crowding": float(self.mean_crowding),
            "min_crowding": float(self.min_crowding),
            "max_crowding": float(self.max_crowding),
            "kakeya_avg_to_min_ratio": float(self.kakeya_avg_to_min_ratio),
            "effective_density_avg_to_min": float(self.effective_density_avg_to_min),
            "linear_ref_avg_to_min_ratio": float(self.linear_ref_avg_to_min_ratio),
            "nonlinear_funnel_excess": float(self.nonlinear_funnel_excess),
            "superharmonic_F_center": float(self.superharmonic_F_center),
            "superharmonic_laplacian": float(self.superharmonic_laplacian),
            "superharmonic_holds": bool(self.superharmonic_holds),
        }


def kakeya_superharmonic_potential_3d(
    b: np.ndarray,
    v: np.ndarray,
    t: float,
    w1: float,
    w2: float,
    delta: float = 0.05,
) -> float:
    """Evaluate the exact 3D superharmonic potential ``F(t, w1, w2)`` for rays ``b + t v``."""
    b_arr = np.asarray(b, dtype=np.float64).reshape(-1)
    v_arr = np.asarray(v, dtype=np.float64).reshape(-1)
    if b_arr.shape != v_arr.shape or len(b_arr) == 0:
        raise ValueError("b and v must be nonempty 1D arrays of equal length.")
    db = b_arr[:, None] - b_arr[None, :]
    dv = v_arr[:, None] - v_arr[None, :]
    r_sq = (db + t * dv) ** 2 + (w1 * w1 + w2 * w2) * (dv ** 2)
    denom = np.sqrt(r_sq) + float(delta)
    return float(np.mean(1.0 / denom))


def kakeya_superharmonic_laplacian_3d(
    b: np.ndarray,
    v: np.ndarray,
    t: float = 0.0,
    w1: float = 0.1,
    w2: float = 0.0,
    delta: float = 0.05,
    step: float = 1e-3,
) -> Tuple[float, float]:
    """Return ``(F(t,w1,w2), Delta F(t,w1,w2))`` via 7-point 3D central finite difference."""
    f0 = kakeya_superharmonic_potential_3d(b, v, t, w1, w2, delta=delta)
    ft = (
        kakeya_superharmonic_potential_3d(b, v, t + step, w1, w2, delta=delta)
        + kakeya_superharmonic_potential_3d(b, v, t - step, w1, w2, delta=delta)
        - 2.0 * f0
    ) / (step * step)
    fw1 = (
        kakeya_superharmonic_potential_3d(b, v, t, w1 + step, w2, delta=delta)
        + kakeya_superharmonic_potential_3d(b, v, t, w1 - step, w2, delta=delta)
        - 2.0 * f0
    ) / (step * step)
    fw2 = (
        kakeya_superharmonic_potential_3d(b, v, t, w1, w2 + step, delta=delta)
        + kakeya_superharmonic_potential_3d(b, v, t, w1, w2 - step, delta=delta)
        - 2.0 * f0
    ) / (step * step)
    return f0, float(ft + fw1 + fw2)


def _slice_lq_crowding(X: np.ndarray, q: float, delta: float) -> float:
    """Soft delta-ball L^q crowding norm ``mean_i (mean_j exp(-||x_i - x_j||^2 / (2 delta^2)))^(q-1)``."""
    diffs = X[:, None, :] - X[None, :, :]
    sq_dists = np.sum(diffs * diffs, axis=-1)
    K = np.exp(-sq_dists / max(2.0 * delta * delta, 1e-12))
    rho = np.mean(K, axis=1)  # in [1/N, 1]
    return float(np.mean(np.maximum(rho, 1e-12) ** (q - 1.0)))


def audit_kakeya_trajectory_crowding(
    trajectories: np.ndarray,
    *,
    delta: Optional[float] = None,
    effective_dim: Optional[float] = None,
) -> KakeyaFlowReport:
    """Audit a multi-layer / multi-time trajectory tensor ``(T, N, d)`` for Kakeya crowding.

    Compares actual slice ``L^q`` crowding (with ``q = d_eff / (d_eff - 1)``) against
    the best-fit linear ray bundle ``h_lin(t) = b + t v``. Healthy linear/disentangled
    flows obey Theorem 1.1 (low ``nonlinear_funnel_excess``), whereas nonlinear feature
    collapse / attention sinks drive a large funnel excess above the linear bundle.
    """
    H = np.asarray(trajectories, dtype=np.float64)
    if H.ndim != 3 or H.shape[0] < 2 or H.shape[1] < 2:
        raise ValueError("trajectories must have shape (T, N, d) with T >= 2, N >= 2.")
    T, N, d = H.shape

    # Normalize global scale by RMS state norm at t=0 so delta is scale-invariant
    rms0 = max(float(np.sqrt(np.mean(np.sum(H[0] ** 2, axis=-1)))), 1e-8)
    Hn = H / rms0

    # Estimate participation-based effective dimension (>= 2.0 so q = d/(d-1) <= 2.0)
    if effective_dim is None:
        X0 = Hn[0] - np.mean(Hn[0], axis=0, keepdims=True)
        cov = (X0.T @ X0) / float(N)
        evals = np.maximum(np.linalg.eigvalsh(0.5 * (cov + cov.T)), 0.0)
        s1 = float(np.sum(evals))
        s2 = float(np.sum(evals * evals))
        d_eff = max(2.0, (s1 * s1) / max(s2, 1e-12))
    else:
        d_eff = max(2.0, float(effective_dim))
    q = d_eff / (d_eff - 1.0)

    if delta is None:
        # Automatic scale: ~25% of median pairwise distance at t=0
        d0 = Hn[0, :, None, :] - Hn[0, None, :, :]
        pdist = np.sqrt(np.sum(d0 * d0, axis=-1))
        tri = pdist[np.triu_indices(N, k=1)]
        med = float(np.median(tri)) if len(tri) > 0 else 1.0
        delta_val = max(0.05, 0.25 * med)
    else:
        delta_val = max(1e-4, float(delta))

    # Actual slice crowding across all T slices
    crowdings = tuple(_slice_lq_crowding(Hn[t], q=q, delta=delta_val) for t in range(T))
    mean_c = float(np.mean(crowdings))
    min_c = max(float(np.min(crowdings)), 1e-12)
    max_c = float(np.max(crowdings))
    ratio_actual = mean_c / min_c
    eff_density_ratio = ratio_actual ** (1.0 / max(q - 1.0, 1e-6))

    # Matched linear ray-bundle reference h_lin(t) = b + t v (OLS across t in [-1, 1])
    t_grid = np.linspace(-1.0, 1.0, T)
    t_mean = float(np.mean(t_grid))
    t_var = max(float(np.mean((t_grid - t_mean) ** 2)), 1e-12)
    b_fit = np.mean(Hn, axis=0)  # (N, d)
    v_fit = np.tensordot((t_grid - t_mean) / (T * t_var), Hn, axes=([0], [0]))  # (N, d)
    lin_crowdings = [
        _slice_lq_crowding(b_fit + t_val * v_fit, q=q, delta=delta_val) for t_val in t_grid
    ]
    ratio_linear = float(np.mean(lin_crowdings)) / max(float(np.min(lin_crowdings)), 1e-12)
    # Excess ratio > 1 flags nonlinear funneling / collapse beyond any linear ray bundle
    funnel_excess = ratio_actual / max(ratio_linear, 1e-12)

    # 3D superharmonic potential along top principal axis of the fitted ray bundle
    flat = Hn.reshape(-1, d)
    flat_c = flat - np.mean(flat, axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(flat_c, full_matrices=False)
    axis0 = Vt[0]
    b1 = b_fit @ axis0
    v1 = v_fit @ axis0
    f0, lap = kakeya_superharmonic_laplacian_3d(
        b1, v1, t=0.0, w1=max(0.08, delta_val), w2=0.0, delta=delta_val
    )

    return KakeyaFlowReport(
        n_slices=T,
        n_samples=N,
        ambient_dim=d,
        effective_dim=d_eff,
        kakeya_exponent_q=q,
        delta=delta_val,
        slice_crowding=crowdings,
        mean_crowding=mean_c,
        min_crowding=min_c,
        max_crowding=max_c,
        kakeya_avg_to_min_ratio=ratio_actual,
        effective_density_avg_to_min=float(eff_density_ratio),
        linear_ref_avg_to_min_ratio=ratio_linear,
        nonlinear_funnel_excess=funnel_excess,
        superharmonic_F_center=f0,
        superharmonic_laplacian=lap,
        superharmonic_holds=bool(lap <= 1e-8),
    )


__all__ = [
    "KakeyaFlowReport",
    "audit_kakeya_trajectory_crowding",
    "kakeya_superharmonic_laplacian_3d",
    "kakeya_superharmonic_potential_3d",
]

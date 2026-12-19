"""Signed graph recovery heuristics and log-determinant geometry diagnostics.

The Ihara companion spectrum gives a signal heuristic, not a complexity test.
The square root of the Stein divergence is congruence invariant at zero jitter.
Shortest paths depend on neighborhood selection. Finite sampling and graph
discretization can produce violations even when the underlying room is flat.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass(frozen=True)
class SignedIharaResult:
    leading_real_eig: float
    ramanujan_bulk_radius: float
    ratio_to_ramanujan: float
    above_ramanujan_circle: bool
    spins: np.ndarray
    edge_satisfaction: float


@dataclass(frozen=True)
class Cat0GeometryResult:
    distance_matrix: np.ndarray
    geodesic_matrix: np.ndarray
    mean_cn_violation: float
    p95_cn_violation: float
    frac_positive_curvature: float
    mean_midpoint_excess: float = 0.0
    max_midpoint_excess: float = 0.0


def _midpoint_excess(d, x, y, z, mid):
    """Necessary CAT(0) inequality using two distances to the true midpoint."""
    quarter = 0.25 * d[x, y] ** 2
    def radius(i):
        return math.sqrt(max(0.0, 0.5 * (d[x, i]**2 + d[y, i]**2) - quarter))
    return max(0.0, d[z, mid] - radius(z) - radius(mid))


def audit_signed_ihara_graph(J: np.ndarray, *, bulk_margin: float = 1.05) -> SignedIharaResult:
    """Run exact 2N x 2N Signed Ihara-Bass prime-loop spectral analysis on symmetric signed matrix J."""
    A = np.asarray(J, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] < 2:
        raise ValueError("J must be a square (N, N) matrix with N >= 2")
    N = A.shape[0]
    deg = np.abs(A).sum(axis=1)
    c_eff = float(np.sum(deg * (deg - 1.0)) / max(float(np.sum(deg)), 1.0))
    bulk_r = math.sqrt(max(c_eff, 0.0))

    B = np.block([[np.zeros((N, N)), np.diag(deg - 1.0)], [-np.eye(N), A]])
    vals, vecs = np.linalg.eig(B)
    real_mask = np.abs(vals.imag) < 1e-5
    if not np.any(real_mask):
        spins = np.ones(N, dtype=np.float64)
        lam_max = 0.0
    else:
        r_idx = np.where(real_mask)[0]
        best_i = r_idx[int(np.argmax(vals[r_idx].real))]
        lam_max = float(vals[best_i].real)
        v = vecs[N:, best_i].real
        spins = np.where(v >= 0.0, 1.0, -1.0)

    iu, iv = np.nonzero(np.triu(A, 1))
    sat = float(np.mean(spins[iu] * A[iu, iv] * spins[iv] > 0)) if len(iu) > 0 else 1.0
    ratio = lam_max / max(bulk_r, 1e-6)
    return SignedIharaResult(
        leading_real_eig=lam_max,
        ramanujan_bulk_radius=bulk_r,
        ratio_to_ramanujan=ratio,
        above_ramanujan_circle=bool(ratio > bulk_margin),
        spins=spins,
        edge_satisfaction=sat,
    )


def logdet_affinity_distance_matrix(covs: np.ndarray, *, jitter: float = 1e-9) -> np.ndarray:
    """Stein distance between SPD matrices. Set jitter=0 for exact congruence invariance."""
    S = np.asarray(covs, dtype=np.float64)
    if S.ndim != 3 or S.shape[1] != S.shape[2]:
        raise ValueError("covs must have shape (N, D, D) of SPD covariance matrices")
    N, D, _ = S.shape
    if jitter > 0.0:
        S = S + jitter * np.eye(D, dtype=np.float64)[None, :, :]
    logdets = np.array([float(np.linalg.slogdet(S[i])[1]) for i in range(N)], dtype=np.float64)
    D_mat = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        for j in range(i + 1, N):
            ld_mid = float(np.linalg.slogdet(0.5 * (S[i] + S[j]))[1])
            div = max(0.0, ld_mid - 0.5 * (logdets[i] + logdets[j]))
            d_ij = math.sqrt(div)
            D_mat[i, j] = D_mat[j, i] = d_ij
    return D_mat


def audit_logdet_cat0_geometry(
    covs: np.ndarray,
    *,
    k_nn: int = 5,
    n_triples: int = 2000,
    seed: int = 0,
) -> Cat0GeometryResult:
    """Estimate obstruction to a CAT(0) embedding of the sampled graph metric.

    Legacy CN fields treat a nearest sensor as the midpoint and are heuristic.
    The midpoint_excess fields allow for its displacement, in diameter units.
    A positive value beyond numerical error excludes an isometric CAT(0)
    embedding of those distances. Zero is inconclusive."""
    D_loc = logdet_affinity_distance_matrix(covs)
    N = D_loc.shape[0]
    if N < 3 or n_triples < 1:
        raise ValueError("need at least three sensors and one trial")
    G = np.full((N, N), np.inf, dtype=np.float64)
    np.fill_diagonal(G, 0.0)
    k_use = min(max(1, k_nn), N - 1)
    for i in range(N):
        nbrs = np.argsort(D_loc[i])[1 : k_use + 1]
        for j in nbrs:
            w = float(D_loc[i, j])
            if w < G[i, j]:
                G[i, j] = G[j, i] = w
    for k in range(N):
        G = np.minimum(G, G[:, k : k + 1] + G[k : k + 1, :])

    rng = np.random.default_rng(seed)
    diam = float(np.max(G[np.isfinite(G)])) + 1e-12
    if not np.isfinite(G).all():
        raise ValueError("disconnected sensor graph, increase k_nn")
    excess = []
    viols = []
    for _ in range(n_triples):
        x, y, z = rng.choice(N, size=3, replace=False)
        dxy = G[x, y]
        if dxy < 0.35 * diam:
            continue
        mid = int(np.argmin(np.abs(G[x] - 0.5 * dxy) + np.abs(G[y] - 0.5 * dxy)))
        excess.append(_midpoint_excess(G, x, y, z, mid) / diam)
        lhs = G[z, mid] ** 2
        rhs = 0.5 * (G[z, x] ** 2) + 0.5 * (G[z, y] ** 2) - 0.25 * (dxy ** 2)
        viols.append(max(0.0, (lhs - rhs) / (diam ** 2)))
    arr = np.asarray(viols, dtype=np.float64) if viols else np.zeros(1, dtype=np.float64)
    return Cat0GeometryResult(
        distance_matrix=D_loc,
        geodesic_matrix=G,
        mean_cn_violation=float(np.mean(arr)),
        p95_cn_violation=float(np.percentile(arr, 95)),
        mean_midpoint_excess=float(np.mean(excess)) if excess else 0.0,
        max_midpoint_excess=float(max(excess, default=0.0)),
        frac_positive_curvature=float(np.mean(arr > 0.015)),
    )


__all__ = [
    "SignedIharaResult",
    "Cat0GeometryResult",
    "audit_signed_ihara_graph",
    "logdet_affinity_distance_matrix",
    "audit_logdet_cat0_geometry",
]

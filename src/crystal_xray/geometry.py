"""Layer entanglement, manifold shattering, Hodge-Helmholtz curl, non-abelian holonomy,
collective Renyi curvature, and 2-step Lanczos polar spectral diagnostics.

Pure NumPy + PyTorch implementation (zero SciPy dependency) distilled for fast,
exact FP64 auditing of neural representation trajectories and reasoning graphs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

ArrayLike = Union[np.ndarray, torch.Tensor]


def _to_2d_f64(x: ArrayLike, max_points: Optional[int] = None) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().to(dtype=torch.float64).numpy()
    else:
        arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr.reshape(-1, arr.shape[-1])
    elif arr.ndim != 2:
        raise ValueError(f"Expected 2D (N, D) or 3D (B, T, D) array, got shape {tuple(arr.shape)}")
    if max_points is not None and arr.shape[0] > max_points:
        idx = np.linspace(0, arr.shape[0] - 1, int(max_points), dtype=np.int64)
        arr = arr[idx]
    return arr


# =============================================================================
# 1. Intrinsic Dimension, k-NN Shattering, Linear CKA, Lanczos Polar & Renyi
# =============================================================================


def linear_cka_f64(x: np.ndarray, y: np.ndarray) -> float:
    """Exact FP64 centered Linear CKA in ``[0, 1]``."""
    xc = x - np.mean(x, axis=0, keepdims=True)
    yc = y - np.mean(y, axis=0, keepdims=True)
    cross = xc.T @ yc
    xx = xc.T @ xc
    yy = yc.T @ yc
    num = float(np.sum(cross * cross))
    den = math.sqrt(max(float(np.sum(xx * xx)) * float(np.sum(yy * yy)), 1e-30))
    return float(np.clip(num / den, 0.0, 1.0))


def estimate_twonn_intrinsic_dim(x: np.ndarray, trim_frac: float = 0.05) -> float:
    """Facco et al. (2017) TwoNN intrinsic dimension estimator via 1st/2nd neighbor ratios."""
    n = x.shape[0]
    if n < 4:
        return float(min(x.shape))
    # Vectorized squared Euclidean distances
    sq = np.sum(x * x, axis=1, keepdims=True)
    d2 = np.maximum(sq + sq.T - 2.0 * (x @ x.T), 0.0)
    np.fill_diagonal(d2, np.inf)
    part = np.partition(d2, kth=1, axis=1)[:, :2]
    r1 = np.sqrt(np.maximum(part[:, 0], 0.0))
    r2 = np.sqrt(np.maximum(part[:, 1], 0.0))
    valid = (r1 > 1e-12) & (r2 > r1)
    if not np.any(valid):
        return 0.0
    ratios = np.sort(r2[valid] / r1[valid])
    m = len(ratios)
    if trim_frac > 0.0 and m >= 10:
        cut = max(1, int(round((1.0 - trim_frac) * m)))
        ratios = ratios[:cut]
    mean_log_mu = float(np.mean(np.log(ratios)))
    if mean_log_mu <= 1e-12:
        return float(min(x.shape))
    return float(1.0 / mean_log_mu)


def knn_indices_cosine(x: np.ndarray, k: int) -> np.ndarray:
    """Return top-k cosine nearest-neighbor indices ``(N, k_eff)`` excluding self."""
    n = x.shape[0]
    k_eff = max(1, min(int(k), n - 1))
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    xn = x / np.maximum(norms, 1e-12)
    sim = xn @ xn.T
    np.fill_diagonal(sim, -np.inf)
    idx = np.argpartition(-sim, kth=k_eff - 1, axis=1)[:, :k_eff]
    return idx


def knn_preservation_score(x_prev: np.ndarray, x_curr: np.ndarray, k: int = 8) -> float:
    """Fraction of local k-NN neighborhoods preserved between two representations in ``[0, 1]``."""
    n = min(x_prev.shape[0], x_curr.shape[0])
    if n < 3:
        return 1.0
    k_eff = max(1, min(int(k), n - 1))
    idx_a = knn_indices_cosine(x_prev[:n], k_eff)
    idx_b = knn_indices_cosine(x_curr[:n], k_eff)
    # Vectorized set overlap via broadcast equality: (N, k, 1) == (N, 1, k)
    matches = (idx_a[:, :, None] == idx_b[:, None, :]).any(axis=-1)
    return float(np.mean(matches))


def batched_lanczos_polar_xray(
    h_sym: np.ndarray,
    *,
    max_origins: int = 64,
    eps: float = 1e-12,
) -> Tuple[float, float, str]:
    """2-step batched Lanczos Polar X-Ray on a symmetric normalized graph operator.

    Computes ``(mean_R_pyth, mean_theta_deg, regime)`` across up to ``max_origins``
    origins in a single BLAS3 ``H @ Q1`` matrix multiply.
    """
    h = np.asarray(h_sym, dtype=np.float64)
    n = h.shape[0]
    if n < 3:
        return 0.0, 0.0, "degenerate"
    if max_origins < n:
        orig = np.linspace(0, n - 1, int(max_origins), dtype=np.int64)
    else:
        orig = np.arange(n, dtype=np.int64)
    k_orig = orig.shape[0]
    col_idx = np.arange(k_orig, dtype=np.int64)

    w0 = np.array(h[:, orig], dtype=np.float64, copy=True)
    a0 = w0[orig, col_idx]
    w0[orig, col_idx] -= a0
    b1 = np.linalg.norm(w0, axis=0)
    valid = b1 > eps
    if not np.any(valid):
        return 0.0, 0.0, "disconnected"

    safe_b1 = np.where(valid, b1, 1.0)
    q1 = np.where(valid[None, :], w0 / safe_b1[None, :], 0.0)

    w1 = h @ q1
    w1[orig, col_idx] -= b1
    a1 = np.sum(q1 * w1, axis=0)
    r1 = w1 - q1 * a1[None, :]
    b2 = np.linalg.norm(r1, axis=0)

    r_pyth = np.hypot(a1[valid], b2[valid]) / safe_b1[valid]
    theta_deg = np.degrees(np.arctan2(a1[valid], b2[valid]))
    mean_r = float(np.mean(r_pyth))
    mean_th = float(np.mean(theta_deg))

    if mean_r < 1.0:
        regime = "tree_washout"
    elif mean_r > math.sqrt(2.0):
        regime = "clique_collapse" if mean_th >= 45.0 else "bipartite_bubble_collapse"
    elif mean_th >= 38.0:
        regime = "triangle_clique_drift"
    else:
        regime = "structured_manifold"
    return mean_r, mean_th, regime


def symmetric_knn_operator(x: np.ndarray, k: int = 8) -> np.ndarray:
    """Normalized symmetric self-loop-free k-NN graph operator for Lanczos polar auditing."""
    n = x.shape[0]
    if n < 2:
        return np.zeros((n, n), dtype=np.float64)
    k_eff = max(1, min(int(k), n - 1))
    idx = knn_indices_cosine(x, k_eff)
    rows = np.repeat(np.arange(n), k_eff)
    cols = idx.ravel()
    w = np.zeros((n, n), dtype=np.float64)
    w[rows, cols] = 1.0
    w = np.maximum(w, w.T)
    np.fill_diagonal(w, 0.0)
    deg = np.sum(w, axis=1)
    inv_sd = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    return (w * inv_sd[:, None]) * inv_sd[None, :]


def gaussian_synergy_minus_omega(x: np.ndarray, ridge: float = 1e-4) -> float:
    """Exact 1-inversion Gaussian synergy ``-Omega = log det R + 0.5 sum log(R_ii K_ii)``.

    Negative values indicate redundant collective coding; positive values indicate synergy.
    """
    n, d = x.shape
    if n < 3 or d < 2:
        return 0.0
    xc = x - np.mean(x, axis=0, keepdims=True)
    sigma = (xc.T @ xc) / float(max(n - 1, 1))
    sd = np.sqrt(np.maximum(np.diag(sigma), 1e-12))
    r_mat = sigma / np.outer(sd, sd)
    r_mat = 0.5 * (r_mat + r_mat.T) + float(ridge) * np.eye(d, dtype=np.float64)
    sign, logdet = np.linalg.slogdet(r_mat)
    if sign <= 0:
        return 0.0
    k_mat = np.linalg.inv(r_mat)
    prod = np.maximum(np.diag(r_mat) * np.diag(k_mat), 1e-15)
    return float(logdet + 0.5 * np.sum(np.log(prod)))


def collective_renyi_curvature(
    x: np.ndarray,
    *,
    max_channels: int = 16,
    ridge: float = 1e-3,
) -> Tuple[float, float, float]:
    """Estimate collective Renyi curvature proxy, third count cumulant, and Gaussian synergy.

    Selects the top ``max_channels`` highest-variance axes, binarizes active states above
    channel median, computes exact TAP local pairwise coupling fields ``(H0, J0)``, and
    evaluates the variance-normalized third population-count cumulant ``kappa_3[K]`` and
    non-Gaussian energy-kurtosis curvature score ``gamma_prime`` alongside Gaussian synergy.

    Returns ``(renyi_curvature_gamma, count_skew_kappa3, gaussian_synergy)``.
    """
    n, d = x.shape
    if n < 8 or d < 3:
        return 0.0, 0.0, 0.0

    # Select top-variance channels for clean collective statistics
    var = np.var(x, axis=0)
    m = min(int(max_channels), d)
    top_idx = np.argsort(var)[::-1][:m]
    xs = x[:, top_idx]

    synergy = gaussian_synergy_minus_omega(xs, ridge=ridge)

    # Binarize around channel medians -> balanced {0, 1} neural activity patterns
    med = np.median(xs, axis=0, keepdims=True)
    b = (xs > med).astype(np.float64)
    p = np.clip(np.mean(b, axis=0), 0.02, 0.98)
    eta2 = (b.T @ b) / float(n)
    cov = eta2 - np.outer(p, p)
    chi = p * (1.0 - p)
    np.fill_diagonal(cov, chi)

    # Flat TAP local pairwise energy proxy u(x) = x @ H0 + 0.5 * x^T J0 x
    cov_reg = 0.5 * (cov + cov.T) + float(ridge) * np.eye(m, dtype=np.float64)
    y_mat = (eta2 - np.outer(p, p)) / np.maximum(np.outer(chi, chi), 1e-6)
    np.fill_diagonal(y_mat, 0.0)
    c_ij = 0.5 * np.outer(1.0 - 2.0 * p, 1.0 - 2.0 * p)
    j0 = y_mat - c_ij * (y_mat * y_mat)
    j0 = np.clip(0.5 * (j0 + j0.T), -4.0, 4.0)
    np.fill_diagonal(j0, 0.0)
    h0 = np.log(p / (1.0 - p)) - (j0 @ p) - 0.5 * (1.0 - 2.0 * p) * ((j0 * j0) @ chi)

    # Population count cumulants vs. variance-matched Gaussian expectation
    counts = np.sum(b, axis=1)
    c_mean = float(np.mean(counts))
    c_var = float(np.var(counts))
    k3 = float(np.mean((counts - c_mean) ** 3))
    k3_norm = k3 / max(c_var ** 1.5, 1e-12)

    # Effective energy deformation (superstatistical heavy-tail excess in pairwise energy u):
    # For flat Boltzmann (gamma=0) near weak/moderate coupling, excess kurtosis of u stays ~0;
    # negative Renyi curvature (gamma < 0, collective bursting/temperature fluctuations) produces
    # heavy-tailed energy fluctuations (positive excess kurtosis -> negative gamma estimate).
    u = b @ h0 + 0.5 * np.sum((b @ j0) * b, axis=1)
    u_c = u - float(np.mean(u))
    u_var = float(np.mean(u_c * u_c))
    if u_var > 1e-12:
        u_ex_kurt = float(np.mean(u_c ** 4) / (u_var * u_var) - 3.0)
        # Scale-normalized deformation proxy clipped to physically interpretable range
        gamma_proxy = float(np.clip(-u_ex_kurt / (3.0 + abs(u_ex_kurt)), -1.0, 1.0))
    else:
        gamma_proxy = 0.0

    # Ensure cov_reg is used cleanly (condition diagnostic fallback if needed)
    _ = cov_reg
    return gamma_proxy, k3_norm, synergy


@dataclass
class LayerGeometryResult:
    """Intrinsic geometry, shattering, spectral polar conditioning, and Renyi audit for one layer."""

    layer_name: str
    n_points: int
    dim: int
    intrinsic_dim: float
    effective_rank: float
    participation_ratio: float
    knn_preservation: Optional[float]
    shattering_score: Optional[float]
    linear_cka_prev: Optional[float]
    polar_r_pyth: float
    polar_theta_deg: float
    polar_regime: str
    renyi_curvature: float
    count_skew_kappa3: float
    gaussian_synergy: float
    spectral_condition: float
    top_singular_values: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "layer_name": self.layer_name,
            "n_points": int(self.n_points),
            "dim": int(self.dim),
            "intrinsic_dim": round(float(self.intrinsic_dim), 3),
            "effective_rank": round(float(self.effective_rank), 3),
            "participation_ratio": round(float(self.participation_ratio), 3),
            "knn_preservation": (
                round(float(self.knn_preservation), 4)
                if self.knn_preservation is not None
                else None
            ),
            "shattering_score": (
                round(float(self.shattering_score), 4)
                if self.shattering_score is not None
                else None
            ),
            "linear_cka_prev": (
                round(float(self.linear_cka_prev), 4)
                if self.linear_cka_prev is not None
                else None
            ),
            "polar_r_pyth": round(float(self.polar_r_pyth), 4),
            "polar_theta_deg": round(float(self.polar_theta_deg), 2),
            "polar_regime": self.polar_regime,
            "renyi_curvature": round(float(self.renyi_curvature), 4),
            "count_skew_kappa3": round(float(self.count_skew_kappa3), 4),
            "gaussian_synergy": round(float(self.gaussian_synergy), 4),
            "spectral_condition": round(float(self.spectral_condition), 4),
            "top_singular_values": [round(float(v), 5) for v in self.top_singular_values],
        }


@dataclass
class LayerEntanglementReport:
    """Multi-layer manifold shattering and geometry trajectory summary."""

    layers: List[LayerGeometryResult]
    mean_shattering: float
    max_shattering: float
    max_shattering_layer: Optional[str]
    mean_intrinsic_dim: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mean_shattering": round(float(self.mean_shattering), 4),
            "max_shattering": round(float(self.max_shattering), 4),
            "max_shattering_layer": self.max_shattering_layer,
            "mean_intrinsic_dim": round(float(self.mean_intrinsic_dim), 3),
            "layers": [lg.to_dict() for lg in self.layers],
        }


def analyze_layer_geometry(
    activations: ArrayLike,
    *,
    prev_activations: Optional[ArrayLike] = None,
    layer_name: str = "layer_0",
    k_neighbors: int = 8,
    max_points: int = 256,
    renyi_channels: int = 16,
    top_k_singular: int = 8,
) -> LayerGeometryResult:
    """Compute intrinsic dimension, k-NN shattering, polar Lanczos X-ray, and Renyi curvature."""
    x = _to_2d_f64(activations, max_points=max_points)
    n, d = x.shape
    xc = x - np.mean(x, axis=0, keepdims=True)
    svals = np.linalg.svd(xc, compute_uv=False)

    s_sum = float(np.sum(svals))
    if s_sum > 1e-18:
        p = svals / s_sum
        p_pos = p[p > 1e-18]
        eff_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    else:
        eff_rank = 0.0
    lam = svals * svals
    lam_sum = float(np.sum(lam))
    pr = (lam_sum * lam_sum) / max(float(np.sum(lam * lam)), 1e-30) if lam_sum > 1e-24 else 0.0

    k_sv = min(int(top_k_singular), len(svals))
    top_sv = svals[:k_sv].tolist()
    cond = float(svals[0] / max(svals[k_sv - 1], 1e-12)) if k_sv >= 2 else 1.0

    id_est = estimate_twonn_intrinsic_dim(x)

    if prev_activations is not None:
        xp = _to_2d_f64(prev_activations, max_points=max_points)
        m = min(x.shape[0], xp.shape[0])
        pres = knn_preservation_score(xp[:m], x[:m], k=k_neighbors)
        shatter = float(1.0 - pres)
        cka_prev = linear_cka_f64(xp[:m], x[:m])
    else:
        pres = None
        shatter = None
        cka_prev = None

    knn_op = symmetric_knn_operator(x, k=min(k_neighbors, max(1, n - 1)))
    r_pyth, theta_deg, regime = batched_lanczos_polar_xray(knn_op)
    gamma_renyi, k3_norm, synergy = collective_renyi_curvature(
        x, max_channels=renyi_channels
    )

    return LayerGeometryResult(
        layer_name=layer_name,
        n_points=n,
        dim=d,
        intrinsic_dim=id_est,
        effective_rank=eff_rank,
        participation_ratio=pr,
        knn_preservation=pres,
        shattering_score=shatter,
        linear_cka_prev=cka_prev,
        polar_r_pyth=r_pyth,
        polar_theta_deg=theta_deg,
        polar_regime=regime,
        renyi_curvature=gamma_renyi,
        count_skew_kappa3=k3_norm,
        gaussian_synergy=synergy,
        spectral_condition=cond,
        top_singular_values=top_sv,
    )


def layer_entanglement_and_shattering(
    layer_activations: Union[
        ArrayLike,
        Sequence[ArrayLike],
        Mapping[str, ArrayLike],
    ],
    *,
    k_neighbors: int = 8,
    max_points: int = 256,
    renyi_channels: int = 16,
) -> LayerEntanglementReport:
    """Audit manifold shattering, intrinsic dimension, polar conditioning, and Renyi curvature across layers."""
    if isinstance(layer_activations, (np.ndarray, torch.Tensor)):
        items: List[Tuple[str, ArrayLike]] = [("layer_0", layer_activations)]
    elif isinstance(layer_activations, Mapping):
        items = list(layer_activations.items())
    else:
        items = [(f"layer_{i}", arr) for i, arr in enumerate(layer_activations)]

    if not items:
        raise ValueError("layer_activations must contain at least one layer")

    results: List[LayerGeometryResult] = []
    prev_arr: Optional[ArrayLike] = None
    for name, arr in items:
        res = analyze_layer_geometry(
            arr,
            prev_activations=prev_arr,
            layer_name=str(name),
            k_neighbors=k_neighbors,
            max_points=max_points,
            renyi_channels=renyi_channels,
        )
        results.append(res)
        prev_arr = arr

    shatter_pairs = [
        (r.layer_name, r.shattering_score)
        for r in results
        if r.shattering_score is not None
    ]
    if shatter_pairs:
        mean_sh = float(np.mean([s for _, s in shatter_pairs]))
        max_name, max_sh = max(shatter_pairs, key=lambda kv: kv[1])
    else:
        mean_sh = 0.0
        max_name, max_sh = None, 0.0

    mean_id = float(np.mean([r.intrinsic_dim for r in results]))
    return LayerEntanglementReport(
        layers=results,
        mean_shattering=mean_sh,
        max_shattering=float(max_sh),
        max_shattering_layer=max_name,
        mean_intrinsic_dim=mean_id,
    )


# =============================================================================
# 2. Exact Discrete Hodge-Helmholtz 1-Form Curl & Non-Abelian Layer Holonomy
# =============================================================================


@dataclass
class HodgeHolonomyResult:
    """Exact orthogonal Hodge-Helmholtz decomposition and non-abelian transport holonomy."""

    n_nodes: int
    n_edges: int
    n_triangles: int
    grad_frac: float
    curl_frac: float
    harm_frac: float
    holonomy_error: float
    max_loop_holonomy: float
    sheaf_dirichlet_energy: float
    is_conservative: bool
    edges: List[Tuple[int, int]] = field(default_factory=list)
    triangles: List[Tuple[int, int, int]] = field(default_factory=list)
    potential: Optional[np.ndarray] = None
    omega: Optional[np.ndarray] = None
    omega_grad: Optional[np.ndarray] = None
    omega_curl: Optional[np.ndarray] = None
    omega_harm: Optional[np.ndarray] = None
    edge_inconsistency: Optional[np.ndarray] = None
    robust_edge_inconsistency: Optional[np.ndarray] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_nodes": int(self.n_nodes),
            "n_edges": int(self.n_edges),
            "n_triangles": int(self.n_triangles),
            "grad_frac": round(float(self.grad_frac), 6),
            "curl_frac": round(float(self.curl_frac), 6),
            "harm_frac": round(float(self.harm_frac), 6),
            "holonomy_error": round(float(self.holonomy_error), 6),
            "max_loop_holonomy": round(float(self.max_loop_holonomy), 6),
            "sheaf_dirichlet_energy": round(float(self.sheaf_dirichlet_energy), 6),
            "is_conservative": bool(self.is_conservative),
        }


def _build_simplicial_complex(
    n_nodes: int,
    directed_flows: Sequence[Tuple[int, int, float]],
) -> Tuple[List[Tuple[int, int]], np.ndarray, List[Tuple[int, int, int]]]:
    edge_acc: Dict[Tuple[int, int], List[float]] = {}
    for u, v, w in directed_flows:
        ui, vi = int(u), int(v)
        if ui == vi:
            continue
        if ui < vi:
            edge_acc.setdefault((ui, vi), []).append(float(w))
        else:
            edge_acc.setdefault((vi, ui), []).append(-float(w))

    edges = sorted(edge_acc.keys())
    omega = np.array(
        [sum(edge_acc[e]) / float(len(edge_acc[e])) for e in edges],
        dtype=np.float64,
    )
    edge_set = set(edges)
    adj: Dict[int, set[int]] = {i: set() for i in range(n_nodes)}
    for i, j in edges:
        adj[i].add(j)

    triangles: List[Tuple[int, int, int]] = []
    for i, j in edges:
        common = adj[i] & adj[j]
        for k in sorted(common):
            if k > j and (j, k) in edge_set and (i, k) in edge_set:
                triangles.append((i, j, k))
    return edges, omega, triangles


def _coboundary_matrices(
    n_nodes: int,
    edges: Sequence[Tuple[int, int]],
    triangles: Sequence[Tuple[int, int, int]],
) -> Tuple[np.ndarray, np.ndarray]:
    n_e = len(edges)
    n_t = len(triangles)
    d0 = np.zeros((n_e, n_nodes), dtype=np.float64)
    edge_to_idx: Dict[Tuple[int, int], int] = {}
    for idx, (u, v) in enumerate(edges):
        d0[idx, u] = -1.0
        d0[idx, v] = 1.0
        edge_to_idx[(u, v)] = idx

    d1 = np.zeros((n_t, n_e), dtype=np.float64)
    for t_idx, (i, j, k) in enumerate(triangles):
        d1[t_idx, edge_to_idx[(i, j)]] = 1.0
        d1[t_idx, edge_to_idx[(j, k)]] = 1.0
        d1[t_idx, edge_to_idx[(i, k)]] = -1.0
    return d0, d1


def _solve_l1_hodge_irls(
    n_nodes: int,
    edges: Sequence[Tuple[int, int]],
    omega: np.ndarray,
    phi_init: np.ndarray,
    iters: int = 12,
    eps_irls: float = 1e-3,
) -> np.ndarray:
    """L1-Hodge iteratively reweighted least squares (immune to outlier leverage smear)."""
    if len(edges) == 0:
        return phi_init.copy()
    ij = np.asarray(edges, dtype=np.int64)
    u_i, v_i = ij[:, 0], ij[:, 1]
    phi_rob = phi_init.copy()
    diag_idx = np.arange(n_nodes)

    for _ in range(iters):
        res = np.abs(omega - (phi_rob[v_i] - phi_rob[u_i]))
        w = 1.0 / np.maximum(res, eps_irls)
        ridge = max(float(np.mean(w)) * 1e-12, 1e-15)
        lap = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        np.add.at(lap, (u_i, u_i), w)
        np.add.at(lap, (v_i, v_i), w)
        np.add.at(lap, (u_i, v_i), -w)
        np.add.at(lap, (v_i, u_i), -w)
        lap[diag_idx, diag_idx] += ridge

        rhs = np.zeros(n_nodes, dtype=np.float64)
        wo = w * omega
        np.add.at(rhs, v_i, wo)
        np.add.at(rhs, u_i, -wo)
        try:
            phi_rob = np.linalg.solve(lap, rhs)
        except np.linalg.LinAlgError:
            phi_rob = np.linalg.lstsq(lap, rhs, rcond=None)[0]
        phi_rob = phi_rob - float(np.mean(phi_rob))
    return phi_rob


def _hodge_decompose_graph(
    n_nodes: int,
    directed_flows: Sequence[Tuple[int, int, float]],
) -> Tuple[
    List[Tuple[int, int]],
    List[Tuple[int, int, int]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    float,
    float,
    np.ndarray,
    np.ndarray,
]:
    edges, omega, triangles = _build_simplicial_complex(n_nodes, directed_flows)
    n_e = len(edges)
    if n_e == 0:
        z = np.zeros(0, dtype=np.float64)
        zv = np.zeros(n_nodes, dtype=np.float64)
        return [], [], zv, z, z, z, z, 1.0, 0.0, 0.0, z, z

    d0, d1 = _coboundary_matrices(n_nodes, edges, triangles)
    phi = np.linalg.lstsq(d0, omega, rcond=None)[0]
    phi = phi - float(np.mean(phi))
    omega_grad = d0 @ phi

    if len(triangles) > 0:
        psi = np.linalg.lstsq(d1.T, omega, rcond=None)[0]
        omega_curl = d1.T @ psi
    else:
        omega_curl = np.zeros_like(omega)

    omega_harm = omega - omega_grad - omega_curl
    tot_e2 = float(np.sum(omega * omega))
    if tot_e2 < 1e-18:
        g_f, c_f, h_f = 1.0, 0.0, 0.0
    else:
        g_f = float(np.sum(omega_grad * omega_grad) / tot_e2)
        c_f = float(np.sum(omega_curl * omega_curl) / tot_e2)
        h_f = float(np.sum(omega_harm * omega_harm) / tot_e2)

    inconsistency = np.abs(omega_curl + omega_harm)
    phi_rob = _solve_l1_hodge_irls(n_nodes, edges, omega, phi)
    ij = np.asarray(edges, dtype=np.int64)
    robust_inc = np.abs(omega - (phi_rob[ij[:, 1]] - phi_rob[ij[:, 0]]))
    return (
        edges,
        triangles,
        phi,
        omega,
        omega_grad,
        omega_curl,
        omega_harm,
        g_f,
        c_f,
        h_f,
        inconsistency,
        robust_inc,
    )


def _orthogonal_procrustes_map(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve min_{R in O(r)} ||X R - Y||_F via exact FP64 SVD."""
    u, _, vt = np.linalg.svd(x.T @ y, full_matrices=False)
    return u @ vt


def _sheaf_coboundary_energy(
    n_nodes: int,
    edges: Sequence[Tuple[int, int]],
    rotations: np.ndarray,
    sections: np.ndarray,
) -> float:
    """Normalized sheaf Dirichlet energy ``||delta_F s||^2 / ||s||^2``."""
    n_e = len(edges)
    if n_e == 0:
        return 0.0
    d = rotations.shape[-1]
    # sections: (n_nodes, d, k) or (n_nodes, d)
    sec = sections if sections.ndim == 3 else sections[:, :, None]
    norm_sq = float(np.sum(sec * sec))
    if norm_sq <= 1e-18:
        return 0.0
    diff_sq = 0.0
    for idx, (u, v) in enumerate(edges):
        # Transport u -> v: R_{uv}^T @ s_u - s_v (or R_{uv} @ s_u - s_v depending on convention)
        res = rotations[idx] @ sec[u] - sec[v]
        diff_sq += float(np.sum(res * res))
    return diff_sq / norm_sq


def hodge_holonomy_audit(
    layer_activations: Optional[Union[Sequence[ArrayLike], Mapping[str, ArrayLike]]] = None,
    *,
    n_nodes: Optional[int] = None,
    directed_flows: Optional[Sequence[Tuple[int, int, float]]] = None,
    rotations: Optional[np.ndarray] = None,
    closed_walk: Optional[Sequence[Tuple[int, bool]]] = None,
    subspace_dim: int = 8,
    max_points: int = 192,
) -> HodgeHolonomyResult:
    """Audit path consistency via Discrete Hodge-Helmholtz curl and non-abelian O(d) holonomy.

    Supports two modes:
      1. **Explicit graph mode** (``n_nodes`` + ``directed_flows``):
         Runs exact FP64 Hodge-Helmholtz decomposition ``omega = grad + curl + harm`` plus
         optional non-abelian loop holonomy ``||prod R_e - I||_F / sqrt(d)`` when ``rotations``
         and ``closed_walk`` are supplied.
      2. **Layer trajectory mode** (``layer_activations`` list/dict of >= 3 layers):
         Projects each layer onto its leading ``subspace_dim`` PCA coordinates, fits orthogonal
         Procrustes transition operators ``R_{a->b}`` across adjacent and 2-hop chord edges,
         measures exact triangle holonomy ``||R_{ca} R_{bc} R_{ab} - I||_F / sqrt(r)`` and
         sheaf Dirichlet energy, and decomposes the induced directed transport 1-form into
         conservative gradient vs. cyclic curl vs. topological harmonic components.
    """
    if directed_flows is not None:
        if n_nodes is None:
            n_nodes = 1 + max((max(int(u), int(v)) for u, v, _ in directed_flows), default=-1)
        (
            edges,
            triangles,
            phi,
            omega,
            w_grad,
            w_curl,
            w_harm,
            g_f,
            c_f,
            h_f,
            inc,
            rob_inc,
        ) = _hodge_decompose_graph(int(n_nodes), directed_flows)

        hol_err = 0.0
        max_hol = 0.0
        sheaf_e = 0.0
        if rotations is not None:
            rots = np.asarray(rotations, dtype=np.float64)
            d = rots.shape[-1]
            if closed_walk is not None and len(closed_walk) > 0:
                prod = np.eye(d, dtype=np.float64)
                for edge_idx, backwards in closed_walk:
                    t = rots[int(edge_idx)]
                    prod = (t.T if backwards else t) @ prod
                hol_err = float(np.linalg.norm(prod - np.eye(d)) / math.sqrt(float(d)))
                max_hol = hol_err
            elif len(triangles) > 0 and rots.shape[0] == len(edges):
                e_map = {e: idx for idx, e in enumerate(edges)}
                hols: List[float] = []
                for i, j, k in triangles:
                    r_ij = rots[e_map[(i, j)]]
                    r_jk = rots[e_map[(j, k)]]
                    r_ik = rots[e_map[(i, k)]]
                    loop = r_ik.T @ r_jk @ r_ij
                    hols.append(float(np.linalg.norm(loop - np.eye(d)) / math.sqrt(float(d))))
                hol_err = float(np.mean(hols))
                max_hol = float(np.max(hols))

            if rots.shape[0] == len(edges):
                # Evaluate sheaf Dirichlet energy on canonical unit basis section
                sec = np.broadcast_to(np.eye(d, dtype=np.float64)[None, :, :], (int(n_nodes), d, d)).copy()
                sheaf_e = _sheaf_coboundary_energy(int(n_nodes), edges, rots, sec)

        is_cons = bool((c_f + h_f) < 0.05 and hol_err < 0.15)
        return HodgeHolonomyResult(
            n_nodes=int(n_nodes),
            n_edges=len(edges),
            n_triangles=len(triangles),
            grad_frac=g_f,
            curl_frac=c_f,
            harm_frac=h_f,
            holonomy_error=hol_err,
            max_loop_holonomy=max_hol,
            sheaf_dirichlet_energy=sheaf_e,
            is_conservative=is_cons,
            edges=edges,
            triangles=triangles,
            potential=phi,
            omega=omega,
            omega_grad=w_grad,
            omega_curl=w_curl,
            omega_harm=w_harm,
            edge_inconsistency=inc,
            robust_edge_inconsistency=rob_inc,
        )

    if layer_activations is None:
        raise ValueError("Provide either layer_activations or (n_nodes, directed_flows)")

    if isinstance(layer_activations, Mapping):
        raw_layers = list(layer_activations.values())
    else:
        raw_layers = list(layer_activations)

    n_layers = len(raw_layers)
    if n_layers < 2:
        return HodgeHolonomyResult(
            n_nodes=n_layers,
            n_edges=0,
            n_triangles=0,
            grad_frac=1.0,
            curl_frac=0.0,
            harm_frac=0.0,
            holonomy_error=0.0,
            max_loop_holonomy=0.0,
            sheaf_dirichlet_energy=0.0,
            is_conservative=True,
        )

    mats = [_to_2d_f64(arr, max_points=max_points) for arr in raw_layers]
    n_pts = min(m.shape[0] for m in mats)
    min_d = min(m.shape[1] for m in mats)
    r = max(2, min(int(subspace_dim), min_d, n_pts - 1))

    # Project each layer into its top-r centered PCA basis, keeping unit RMS scale per layer
    coords: List[np.ndarray] = []
    for m in mats:
        mc = m[:n_pts] - np.mean(m[:n_pts], axis=0, keepdims=True)
        u, s, _ = np.linalg.svd(mc, full_matrices=False)
        z = u[:, :r] * s[:r][None, :]
        rms = float(np.sqrt(np.mean(z * z)))
        coords.append(z / max(rms, 1e-12))

    # Build a triangulated layer transition complex: adjacent edges (i, i+1) + skip chords (i, i+2)
    edge_pairs: List[Tuple[int, int]] = []
    for i in range(n_layers - 1):
        edge_pairs.append((i, i + 1))
    for i in range(n_layers - 2):
        edge_pairs.append((i, i + 2))
    edge_pairs = sorted(set(edge_pairs))

    rot_map: Dict[Tuple[int, int], np.ndarray] = {}
    flows: List[Tuple[int, int, float]] = []
    for u, v in edge_pairs:
        # Fit orthogonal transport R_{u->v} minimizing ||Z_u @ R^T - Z_v||_F  <=>  R @ z_u ~ z_v
        q_uv = _orthogonal_procrustes_map(coords[u], coords[v])  # coords[u] @ q_uv ~ coords[v]
        r_uv = q_uv.T
        rot_map[(u, v)] = r_uv
        # Antisymmetric transport angle / signed alignment residual 1-form
        # Trace of skew part of R_{u->v} + signed log-condition change
        aligned = coords[u] @ q_uv
        err_uv = float(np.linalg.norm(aligned - coords[v]) / max(np.linalg.norm(coords[v]), 1e-12))
        # Directed potential step = log(RMS_v / RMS_u) + signed transport residual asymmetry
        rms_u = float(np.sqrt(np.mean((mats[u][:n_pts] - mats[u][:n_pts].mean(axis=0)) ** 2)))
        rms_v = float(np.sqrt(np.mean((mats[v][:n_pts] - mats[v][:n_pts].mean(axis=0)) ** 2)))
        log_gain = math.log(max(rms_v, 1e-12) / max(rms_u, 1e-12))
        # Add signed residual bias (vanishes identically when transport is exact orthogonal!)
        skew_part = 0.5 * (r_uv - r_uv.T)
        twist_mag = float(np.linalg.norm(skew_part) / math.sqrt(float(r)))
        flows.append((u, v, log_gain + err_uv * twist_mag))

    (
        edges,
        triangles,
        phi,
        omega,
        w_grad,
        w_curl,
        w_harm,
        g_f,
        c_f,
        h_f,
        inc,
        rob_inc,
    ) = _hodge_decompose_graph(n_layers, flows)

    rot_arr = np.stack([rot_map[e] for e in edges], axis=0)
    hols: List[float] = []
    for i, j, k in triangles:
        loop = rot_map[(i, k)].T @ rot_map[(j, k)] @ rot_map[(i, j)]
        hols.append(float(np.linalg.norm(loop - np.eye(r)) / math.sqrt(float(r))))

    hol_err = float(np.mean(hols)) if hols else 0.0
    max_hol = float(np.max(hols)) if hols else 0.0

    # Sheaf Dirichlet energy of actual layer coordinates (n_layers, r, n_pts)
    sec = np.stack([z.T for z in coords], axis=0)  # (L, r, N)
    sheaf_e = _sheaf_coboundary_energy(n_layers, edges, rot_arr, sec)

    is_cons = bool((c_f + h_f) < 0.05 and hol_err < 0.15)
    return HodgeHolonomyResult(
        n_nodes=n_layers,
        n_edges=len(edges),
        n_triangles=len(triangles),
        grad_frac=g_f,
        curl_frac=c_f,
        harm_frac=h_f,
        holonomy_error=hol_err,
        max_loop_holonomy=max_hol,
        sheaf_dirichlet_energy=sheaf_e,
        is_conservative=is_cons,
        edges=edges,
        triangles=triangles,
        potential=phi,
        omega=omega,
        omega_grad=w_grad,
        omega_curl=w_curl,
        omega_harm=w_harm,
        edge_inconsistency=inc,
        robust_edge_inconsistency=rob_inc,
    )


__all__ = [
    "HodgeHolonomyResult",
    "LayerEntanglementReport",
    "LayerGeometryResult",
    "analyze_layer_geometry",
    "batched_lanczos_polar_xray",
    "collective_renyi_curvature",
    "estimate_twonn_intrinsic_dim",
    "gaussian_synergy_minus_omega",
    "hodge_holonomy_audit",
    "knn_preservation_score",
    "layer_entanglement_and_shattering",
    "linear_cka_f64",
]

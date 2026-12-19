"""ELPO Relational Attention Geometry (S + A), Zero-Training Curl, and Head Concentration.

Decomposes attention weight/logit matrices or QK bilinear operators ``W_QK = W_q^T W_k``
orthogonally into:
  - Symmetric Line Operations ``S = 0.5 * (M + M^T)`` (undirected similarity / equivalence),
  - Skew-Symmetric Oriented Plane Operations ``A = 0.5 * (M - M^T)`` (directed relational flow
    and 2D bivector / symplectic area),
satisfying the exact Frobenius Pythagorean identity ``||M||_F^2 = ||S||_F^2 + ||A||_F^2``.

Uses pure NumPy/PyTorch (via Hermitian eigen-decomposition of ``i * A`` for canonical skew-symmetric
oriented planes) with zero SciPy dependency and machine-precision reconstruction (~1e-15 in FP64).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

ArrayLike = Union[np.ndarray, torch.Tensor]


def _to_f64(x: ArrayLike) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().to(dtype=torch.float64).numpy()
    return np.asarray(x, dtype=np.float64)


def _gini_rows(probs: np.ndarray) -> np.ndarray:
    """Vectorized Gini coefficient in ``[0, 1]`` along the last axis of non-negative rows."""
    p = np.maximum(probs, 0.0)
    n = p.shape[-1]
    if n <= 1:
        return np.zeros(p.shape[:-1], dtype=np.float64)
    ps = np.sort(p, axis=-1)
    tot = np.sum(ps, axis=-1)
    idx = np.arange(1, n + 1, dtype=np.float64)
    num = np.sum((2.0 * idx - float(n) - 1.0) * ps, axis=-1)
    denom = float(n) * np.maximum(tot, 1e-18)
    return np.clip(num / denom, 0.0, 1.0)


def _ensure_row_probs(mat: np.ndarray) -> np.ndarray:
    """Convert attention logits to row probabilities via stable softmax if not already probabilities."""
    row_sums = np.sum(mat, axis=-1)
    if np.all(mat >= -1e-6) and np.allclose(row_sums, 1.0, atol=1e-2):
        p = np.maximum(mat, 0.0)
        return p / np.maximum(np.sum(p, axis=-1, keepdims=True), 1e-18)
    shifted = mat - np.max(mat, axis=-1, keepdims=True)
    ex = np.exp(np.clip(shifted, -60.0, 0.0))
    return ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1e-18)


def _skew_canonical_planes(
    a_sub: np.ndarray,
    u_basis: np.ndarray,
    tol: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact canonical oriented-plane decomposition of real skew-symmetric ``A_sub`` via ``eigh(1j * A_sub)``.

    For real skew-symmetric ``A = -A^T``, ``H = i A`` is complex Hermitian with real eigenvalue pairs
    ``(+sigma_j, -sigma_j)``. If ``H v = sigma v`` with ``v = (a + i b)/sqrt(2)`` (``||v|| = 1``), then
    ``a, b`` are exact unit orthogonal vectors satisfying ``A = sum_j sigma_j (b_j a_j^T - a_j b_j^T)``.
    """
    r = a_sub.shape[0]
    d_model = u_basis.shape[0]
    if r < 2 or float(np.linalg.norm(a_sub)) <= tol:
        return (
            np.zeros((d_model, 0), dtype=np.float64),
            np.zeros((d_model, 0), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
        )

    h_mat = 1j * a_sub
    h_mat = 0.5 * (h_mat + h_mat.conj().T)
    evals, evecs = np.linalg.eigh(h_mat)

    max_ev = float(np.max(np.abs(evals))) if evals.size else 0.0
    thresh = max(tol, 1e-12 * max_ev)
    pos_idx = np.where(evals > thresh)[0]
    if pos_idx.size == 0:
        return (
            np.zeros((d_model, 0), dtype=np.float64),
            np.zeros((d_model, 0), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
        )

    # Sort descending by singular area sigma_j
    pos_idx = pos_idx[np.argsort(evals[pos_idx])[::-1]]
    sigmas = evals[pos_idx].astype(np.float64)
    v_pos = evecs[:, pos_idx]  # (r, P) complex

    # v = (x + i y) / sqrt(2) -> A x = sigma y, A y = -sigma x -> A = sum sigma (y x^T - x y^T)
    # Set plane_a = u_basis @ y, plane_b = u_basis @ x so plane_a @ diag(sigma) @ plane_b^T - T == A!
    x_sub = math.sqrt(2.0) * np.real(v_pos)
    y_sub = math.sqrt(2.0) * np.imag(v_pos)

    # Normalize each plane pair defensively for degenerate singular values
    plane_a_list: List[np.ndarray] = []
    plane_b_list: List[np.ndarray] = []
    plane_w_list: List[float] = []
    for j in range(len(sigmas)):
        xj = x_sub[:, j]
        yj = y_sub[:, j]
        nx = float(np.linalg.norm(xj))
        ny = float(np.linalg.norm(yj))
        if nx <= 1e-12 or ny <= 1e-12:
            continue
        xj = xj / nx
        yj = yj - float(np.dot(yj, xj)) * xj
        ny2 = float(np.linalg.norm(yj))
        if ny2 <= 1e-12:
            continue
        yj = yj / ny2
        # Confirm exact orientation sign: yj^T A xj should be +sigma_j
        proj_val = float(yj @ (a_sub @ xj))
        if proj_val < 0.0:
            xj, yj = yj, xj
            proj_val = -proj_val
        plane_a_list.append(u_basis @ yj)
        plane_b_list.append(u_basis @ xj)
        plane_w_list.append(proj_val)

    if not plane_w_list:
        return (
            np.zeros((d_model, 0), dtype=np.float64),
            np.zeros((d_model, 0), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
        )

    order = np.argsort(plane_w_list)[::-1]
    plane_a = np.stack([plane_a_list[i] for i in order], axis=1)
    plane_b = np.stack([plane_b_list[i] for i in order], axis=1)
    plane_w = np.array([plane_w_list[i] for i in order], dtype=np.float64)
    return plane_a, plane_b, plane_w


@dataclass
class ELPOAttentionResult:
    """ELPO symmetric/skew (S + A) relational attention geometry and curl audit."""

    mode: str  # "attention_matrix" or "qk_weights"
    n_heads: int
    sym_energy_frac: float
    skew_energy_frac: float
    recon_rel_error: float
    mean_triangle_curl: float
    max_triangle_curl: float
    mean_entropy: Optional[float]
    mean_gini: Optional[float]
    per_head_sym_frac: np.ndarray
    per_head_skew_frac: np.ndarray
    head_entropy: Optional[np.ndarray] = None
    head_gini: Optional[np.ndarray] = None
    n_lines: int = 0
    n_planes: int = 0
    line_vecs: Optional[np.ndarray] = None
    line_weights: Optional[np.ndarray] = None
    plane_a: Optional[np.ndarray] = None
    plane_b: Optional[np.ndarray] = None
    plane_weights: Optional[np.ndarray] = None

    def score_pair(self, x: ArrayLike, y: ArrayLike) -> Tuple[float, float, float]:
        """Score vectors ``(x, y)`` under weight-space ELPO ``(total, sym_line, skew_plane)``."""
        if self.line_vecs is None or self.line_weights is None:
            raise ValueError("score_pair requires weight-space ELPO decomposition (pass w_q, w_k)")
        xv = _to_f64(x).reshape(-1)
        yv = _to_f64(y).reshape(-1)
        lx = self.line_vecs.T @ xv
        ly = self.line_vecs.T @ yv
        s_score = float(np.sum(self.line_weights * lx * ly))
        if self.plane_weights is not None and self.plane_weights.size > 0:
            assert self.plane_a is not None and self.plane_b is not None
            ax = self.plane_a.T @ xv
            bx = self.plane_b.T @ xv
            ay = self.plane_a.T @ yv
            by = self.plane_b.T @ yv
            a_score = float(np.sum(self.plane_weights * (ax * by - bx * ay)))
        else:
            a_score = 0.0
        return s_score + a_score, s_score, a_score

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "n_heads": int(self.n_heads),
            "sym_energy_frac": round(float(self.sym_energy_frac), 6),
            "skew_energy_frac": round(float(self.skew_energy_frac), 6),
            "recon_rel_error": float(f"{self.recon_rel_error:.3e}"),
            "mean_triangle_curl": round(float(self.mean_triangle_curl), 6),
            "max_triangle_curl": round(float(self.max_triangle_curl), 6),
            "mean_entropy": (
                round(float(self.mean_entropy), 4) if self.mean_entropy is not None else None
            ),
            "mean_gini": (
                round(float(self.mean_gini), 4) if self.mean_gini is not None else None
            ),
            "n_lines": int(self.n_lines),
            "n_planes": int(self.n_planes),
        }


def compute_elpo_triangle_curl(
    elpo: ELPOAttentionResult,
    x: ArrayLike,
    y: ArrayLike,
    z: ArrayLike,
) -> float:
    """Zero-training Hodge-Peierls discrete curl ``x^T A y + y^T A z + z^T A x`` around a 3-cycle."""
    _, _, w_xy = elpo.score_pair(x, y)
    _, _, w_yz = elpo.score_pair(y, z)
    _, _, w_zx = elpo.score_pair(z, x)
    return float(w_xy + w_yz + w_zx)


def _matrix_triangle_curl(a_skew: np.ndarray, max_nodes: int = 40) -> Tuple[float, float]:
    """Compute exact mean and max absolute triangle curl ``|A_ij + A_jk + A_ki|`` over i < j < k."""
    t = a_skew.shape[0]
    if t < 3:
        return 0.0, 0.0
    if t > max_nodes:
        idx = np.linspace(0, t - 1, int(max_nodes), dtype=np.int64)
        a_sub = a_skew[np.ix_(idx, idx)]
    else:
        a_sub = a_skew
    m = a_sub.shape[0]
    # Exact vectorized 3D tensor: Phi[i, j, k] = A[i, j] + A[j, k] + A[k, i]
    phi = a_sub[:, :, None] + a_sub[None, :, :] + a_sub.T[:, None, :]
    ii, jj, kk = np.triu_indices(m, k=1)[0], None, None
    _ = ii, jj, kk
    # Mask strictly upper-triangular triples i < j < k
    grid = np.arange(m)
    mask = (grid[:, None, None] < grid[None, :, None]) & (grid[None, :, None] < grid[None, None, :])
    vals = np.abs(phi[mask])
    if vals.size == 0:
        return 0.0, 0.0
    return float(np.mean(vals)), float(np.max(vals))


def _decompose_single_qk(
    w_q: np.ndarray,
    w_k: np.ndarray,
    tol: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    stacked = np.concatenate([w_q.T, w_k.T], axis=1)  # (D, 2*d_h)
    u_basis, s_sv, _ = np.linalg.svd(stacked, full_matrices=False)
    keep = s_sv > max(tol, 1e-12 * float(s_sv[0] if s_sv.size else 1.0))
    u = u_basis[:, keep]  # (D, r)

    q_sub = w_q @ u
    k_sub = w_k @ u
    m_sub = q_sub.T @ k_sub
    s_sub = 0.5 * (m_sub + m_sub.T)
    a_sub = 0.5 * (m_sub - m_sub.T)

    # Symmetric lines
    eigvals, eigvecs = np.linalg.eigh(s_sub)
    order = np.argsort(np.abs(eigvals))[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    max_e = float(np.max(np.abs(eigvals))) if eigvals.size else 1.0
    keep_l = np.abs(eigvals) > tol * max(1.0, max_e)
    line_weights = eigvals[keep_l]
    line_vecs = u @ eigvecs[:, keep_l]

    # Skew oriented planes (pure NumPy Hermitian eigh, zero SciPy!)
    plane_a, plane_b, plane_weights = _skew_canonical_planes(a_sub, u, tol=tol)

    m_norm_sq = float(np.sum(m_sub * m_sub))
    s_norm_sq = float(np.sum(s_sub * s_sub))
    a_norm_sq = float(np.sum(a_sub * a_sub))
    sym_frac = s_norm_sq / max(m_norm_sq, 1e-30)
    skew_frac = a_norm_sq / max(m_norm_sq, 1e-30)

    s_rec = (eigvecs[:, keep_l] * line_weights[None, :]) @ eigvecs[:, keep_l].T
    if plane_weights.size > 0:
        pa_sub = u.T @ plane_a
        pb_sub = u.T @ plane_b
        ab = (pa_sub * plane_weights[None, :]) @ pb_sub.T
        a_rec = ab - ab.T
    else:
        a_rec = np.zeros_like(m_sub)
    recon_err = float(
        np.linalg.norm(m_sub - (s_rec + a_rec)) / max(np.linalg.norm(m_sub), 1e-30)
    )
    return line_vecs, line_weights, plane_a, plane_b, plane_weights, sym_frac, skew_frac, recon_err


def elpo_attention_geometry(
    attn_or_wq: ArrayLike,
    w_k: Optional[ArrayLike] = None,
    *,
    skip_bos: bool = False,
    tol: float = 1e-10,
) -> ELPOAttentionResult:
    """Zero-training ELPO ``S + A`` relational decomposition of attention maps or QK weight matrices.

    Two call signatures:
      1. **Attention weights or logits:** ``elpo_attention_geometry(attn)`` where ``attn`` has
         shape ``(T, T)``, ``(H, T, T)``, or ``(B, H, T, T)``. Splits each head into symmetric
         similarity ``S`` vs. antisymmetric directional flow ``A``, computes discrete triangle
         attention curl ``Phi_A(i, j, k) = A_ij + A_jk + A_ki``, and reports normalized head
         entropy and Gini concentration.
      2. **Weight-space QK projections:** ``elpo_attention_geometry(w_q, w_k)`` where ``w_q, w_k``
         have shape ``(d_h, D)`` or ``(H, d_h, D)``. Performs exact subspace-reduced ELPO
         decomposition ``W_QK = W_q^T W_k = S + A`` into orthonormal symmetric lines and
         oriented skew planes.
    """
    if w_k is not None:
        wq_arr = _to_f64(attn_or_wq)
        wk_arr = _to_f64(w_k)
        if wq_arr.shape != wk_arr.shape:
            raise ValueError(
                f"w_q and w_k must have identical shapes, got {wq_arr.shape} vs {wk_arr.shape}"
            )
        if wq_arr.ndim == 2:
            lv, lw, pa, pb, pw, sf, af, rerr = _decompose_single_qk(wq_arr, wk_arr, tol=tol)
            # Intrinsic curl strength from oriented plane singular areas
            mean_c = float(np.mean(pw)) if pw.size else 0.0
            max_c = float(np.max(pw)) if pw.size else 0.0
            return ELPOAttentionResult(
                mode="qk_weights",
                n_heads=1,
                sym_energy_frac=sf,
                skew_energy_frac=af,
                recon_rel_error=rerr,
                mean_triangle_curl=mean_c,
                max_triangle_curl=max_c,
                mean_entropy=None,
                mean_gini=None,
                per_head_sym_frac=np.array([sf], dtype=np.float64),
                per_head_skew_frac=np.array([af], dtype=np.float64),
                n_lines=int(lw.size),
                n_planes=int(pw.size),
                line_vecs=lv,
                line_weights=lw,
                plane_a=pa,
                plane_b=pb,
                plane_weights=pw,
            )
        if wq_arr.ndim == 3:
            n_h = wq_arr.shape[0]
            s_fracs, a_fracs, r_errs, c_means, c_maxs = [], [], [], [], []
            tot_lines, tot_planes = 0, 0
            for h_idx in range(n_h):
                _, lw, _, _, pw, sf, af, rerr = _decompose_single_qk(
                    wq_arr[h_idx], wk_arr[h_idx], tol=tol
                )
                s_fracs.append(sf)
                a_fracs.append(af)
                r_errs.append(rerr)
                c_means.append(float(np.mean(pw)) if pw.size else 0.0)
                c_maxs.append(float(np.max(pw)) if pw.size else 0.0)
                tot_lines += int(lw.size)
                tot_planes += int(pw.size)
            return ELPOAttentionResult(
                mode="qk_weights",
                n_heads=n_h,
                sym_energy_frac=float(np.mean(s_fracs)),
                skew_energy_frac=float(np.mean(a_fracs)),
                recon_rel_error=float(np.max(r_errs)),
                mean_triangle_curl=float(np.mean(c_means)),
                max_triangle_curl=float(np.max(c_maxs)),
                mean_entropy=None,
                mean_gini=None,
                per_head_sym_frac=np.array(s_fracs, dtype=np.float64),
                per_head_skew_frac=np.array(a_fracs, dtype=np.float64),
                n_lines=tot_lines,
                n_planes=tot_planes,
            )
        raise ValueError(f"Expected 2D or 3D w_q/w_k, got shape {wq_arr.shape}")

    # Mode 1: Attention weight / logit tensor
    arr = _to_f64(attn_or_wq)
    if arr.ndim == 2:
        mats = arr[None, :, :]  # (1, T, T)
    elif arr.ndim == 3:
        mats = arr  # (H, T, T)
    elif arr.ndim == 4:
        mats = np.mean(arr, axis=0)  # average across batch -> (H, T, T)
    else:
        raise ValueError(
            f"Expected 2D (T, T), 3D (H, T, T), or 4D (B, H, T, T) attention, got {arr.shape}"
        )

    if mats.shape[-1] != mats.shape[-2]:
        raise ValueError(f"Attention matrices must be square, got {mats.shape}")

    if skip_bos and mats.shape[-1] > 3:
        mats = mats[:, 1:, 1:]

    n_h, seq_len, _ = mats.shape
    s_mat = 0.5 * (mats + np.swapaxes(mats, -1, -2))
    a_mat = 0.5 * (mats - np.swapaxes(mats, -1, -2))

    tot_sq = np.sum(mats * mats, axis=(-2, -1))
    s_sq = np.sum(s_mat * s_mat, axis=(-2, -1))
    a_sq = np.sum(a_mat * a_mat, axis=(-2, -1))
    per_sym = s_sq / np.maximum(tot_sq, 1e-30)
    per_skew = a_sq / np.maximum(tot_sq, 1e-30)
    recon_err = float(
        np.linalg.norm(mats - (s_mat + a_mat)) / max(float(np.linalg.norm(mats)), 1e-30)
    )

    curl_means = []
    curl_maxs = []
    for h_idx in range(n_h):
        cm, cx = _matrix_triangle_curl(a_mat[h_idx])
        curl_means.append(cm)
        curl_maxs.append(cx)

    probs = _ensure_row_probs(mats)
    log_t = math.log(max(seq_len, 2))
    ent_rows = -np.sum(probs * np.log(np.maximum(probs, 1e-18)), axis=-1) / log_t
    head_entropy = np.mean(ent_rows, axis=-1)
    head_gini = np.mean(_gini_rows(probs), axis=-1)

    return ELPOAttentionResult(
        mode="attention_matrix",
        n_heads=n_h,
        sym_energy_frac=float(np.mean(per_sym)),
        skew_energy_frac=float(np.mean(per_skew)),
        recon_rel_error=recon_err,
        mean_triangle_curl=float(np.mean(curl_means)),
        max_triangle_curl=float(np.max(curl_maxs)),
        mean_entropy=float(np.mean(head_entropy)),
        mean_gini=float(np.mean(head_gini)),
        per_head_sym_frac=per_sym,
        per_head_skew_frac=per_skew,
        head_entropy=head_entropy,
        head_gini=head_gini,
    )


__all__ = [
    "ELPOAttentionResult",
    "compute_elpo_triangle_curl",
    "elpo_attention_geometry",
]

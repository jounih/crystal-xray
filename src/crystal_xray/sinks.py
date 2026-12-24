"""Attention-sink detection, outlier kurtosis, spectral rank, and surgical rank-1 shaving.

Pretrained transformer hidden states often develop a massive rank-1 outlier axis
("attention sink" / BOS massive activation) where the leading singular value
``sigma_1`` dwarfs ``sigma_2`` by 25x-500x, while well-conditioned architectures
(such as modern Qwen4-style normalized blocks) keep a clean, smoothly decaying
eigenspectrum without a BOS spike.

This module diagnoses attention sinks and heavy-tailed channel spikes without
applying brute-force ZCA whitening, which amplifies noise floors and distorts
natural representation geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch

ArrayLike = Union[np.ndarray, torch.Tensor]


def _to_numpy_f64(x: ArrayLike) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().to(dtype=torch.float64).numpy()
    return np.asarray(x, dtype=np.float64)


def _restore_like(arr: np.ndarray, ref: ArrayLike) -> ArrayLike:
    if isinstance(ref, torch.Tensor):
        return torch.from_numpy(np.ascontiguousarray(arr)).to(dtype=ref.dtype).to(device=ref.device)
    return np.asarray(arr, dtype=ref.dtype)


@dataclass
class SinkAuditResult:
    """Spectral outlier, BOS spike, kurtosis, and effective-rank audit for one activation tensor."""

    sink_detected: bool
    rank1_sink_detected: bool
    bos_sink_detected: bool
    sink_ratio: float
    sigma_1: float
    sigma_2: float
    ratio_threshold: float
    bos_spike_ratio: Optional[float]
    excess_kurtosis: float
    max_channel_kurtosis: float
    effective_rank: float
    normalized_effective_rank: float
    participation_ratio: float
    diagnosis: str
    explanation: str
    sink_direction: Optional[np.ndarray] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sink_detected": bool(self.sink_detected),
            "rank1_sink_detected": bool(self.rank1_sink_detected),
            "bos_sink_detected": bool(self.bos_sink_detected),
            "sink_ratio": round(float(self.sink_ratio), 4),
            "sigma_1": round(float(self.sigma_1), 6),
            "sigma_2": round(float(self.sigma_2), 6),
            "ratio_threshold": float(self.ratio_threshold),
            "bos_spike_ratio": (
                round(float(self.bos_spike_ratio), 4)
                if self.bos_spike_ratio is not None
                else None
            ),
            "excess_kurtosis": round(float(self.excess_kurtosis), 4),
            "max_channel_kurtosis": round(float(self.max_channel_kurtosis), 4),
            "effective_rank": round(float(self.effective_rank), 4),
            "normalized_effective_rank": round(float(self.normalized_effective_rank), 4),
            "participation_ratio": round(float(self.participation_ratio), 4),
            "diagnosis": self.diagnosis,
            "explanation": self.explanation,
        }


def detect_sinks_and_outliers(
    activations: ArrayLike,
    *,
    ratio_threshold: float = 25.0,
    bos_ratio_threshold: float = 5.0,
    center: bool = False,
    max_rows: int = 4096,
) -> SinkAuditResult:
    """Audit a 2D ``(N, D)`` or 3D ``(B, T, D)`` activation tensor for attention sinks and outliers.

    Computes:
      - Leading singular-value spike ratio ``sigma_1 / sigma_2`` (attention-sink detector).
      - Position-0 BOS spike ratio ``||h_0||_2 / median_{t>=1} ||h_t||_2`` when given ``(B, T, D)``.
      - Global excess kurtosis and worst-channel excess kurtosis.
      - Effective rank (``EffRank`` / ``RankMe``: ``exp(H(sigma / sum(sigma)))``).
      - Spectral participation ratio ``(sum sigma_i^2)^2 / sum sigma_i^4``.
      - Clean vs. spiky diagnosis explaining whether the layer is well-conditioned or dominated
        by a rank-1 / BOS attention sink.
    """
    arr = _to_numpy_f64(activations)
    if arr.ndim == 3:
        bsz, seq_len, dim = arr.shape
        if seq_len >= 2:
            norms = np.linalg.norm(arr, axis=-1)  # (B, T)
            bos_norm = float(np.mean(norms[:, 0]))
            rest_med = float(np.median(norms[:, 1:]))
            bos_spike_ratio: Optional[float] = bos_norm / max(rest_med, 1e-12)
        else:
            bos_spike_ratio = None
        mat = arr.reshape(bsz * seq_len, dim)
    elif arr.ndim == 2:
        bos_spike_ratio = None
        mat = arr
    else:
        raise ValueError(
            f"Expected 2D (N, D) or 3D (B, T, D) activations, got shape {tuple(arr.shape)}"
        )

    n, d = mat.shape
    if n == 0 or d == 0:
        raise ValueError(f"Activations must be non-empty, got shape {(n, d)}")

    if n > max_rows:
        idx = np.linspace(0, n - 1, max_rows, dtype=np.int64)
        mat_work = mat[idx]
    else:
        mat_work = mat

    # Global and per-channel excess kurtosis (0.0 for Gaussian, >> 0 for massive outliers)
    flat = mat_work.reshape(-1)
    mu = float(np.mean(flat))
    centered_flat = flat - mu
    var = float(np.mean(centered_flat * centered_flat))
    excess_kurtosis = (
        float(np.mean(centered_flat ** 4) / (var * var) - 3.0) if var > 1e-24 else 0.0
    )

    ch_mu = np.mean(mat_work, axis=0, keepdims=True)
    ch_c = mat_work - ch_mu
    ch_var = np.mean(ch_c * ch_c, axis=0)
    valid_ch = ch_var > 1e-24
    if np.any(valid_ch):
        ch_m4 = np.mean(ch_c[:, valid_ch] ** 4, axis=0)
        ch_kurt = ch_m4 / (ch_var[valid_ch] ** 2) - 3.0
        max_channel_kurtosis = float(np.max(ch_kurt))
    else:
        max_channel_kurtosis = 0.0

    mat_svd = mat_work - ch_mu if center else mat_work
    min_dim = min(mat_svd.shape)
    if min_dim < 2:
        s1 = float(np.linalg.norm(mat_svd))
        return SinkAuditResult(
            sink_detected=False,
            rank1_sink_detected=False,
            bos_sink_detected=bool(
                bos_spike_ratio is not None and bos_spike_ratio > bos_ratio_threshold
            ),
            sink_ratio=1.0,
            sigma_1=s1,
            sigma_2=0.0,
            ratio_threshold=float(ratio_threshold),
            bos_spike_ratio=bos_spike_ratio,
            excess_kurtosis=excess_kurtosis,
            max_channel_kurtosis=max_channel_kurtosis,
            effective_rank=1.0 if s1 > 1e-12 else 0.0,
            normalized_effective_rank=1.0 if s1 > 1e-12 else 0.0,
            participation_ratio=1.0 if s1 > 1e-12 else 0.0,
            diagnosis="clean",
            explanation="Degenerate rank-1 input shape; insufficient rank for multi-axis sink ratio.",
            sink_direction=None,
        )

    # Exact SVD (use Gram eigendecomposition only if N >> D to keep speed high)
    if mat_svd.shape[0] > 4 * mat_svd.shape[1] and mat_svd.shape[1] <= 1024:
        gram = mat_svd.T @ mat_svd
        gram = 0.5 * (gram + gram.T)
        evals, evecs = np.linalg.eigh(gram)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        svals = np.sqrt(evals)
        v1 = evecs[:, order[0]].astype(np.float64)
    else:
        _, svals, vt = np.linalg.svd(mat_svd, full_matrices=False)
        v1 = np.asarray(vt[0], dtype=np.float64)

    v1_norm = float(np.linalg.norm(v1))
    if v1_norm > 1e-12:
        v1 = v1 / v1_norm

    s1 = float(svals[0])
    s2 = float(svals[1])
    sink_ratio = s1 / max(s2, 1e-12)

    # Effective rank (RankMe / Roy-Vetterli): exp(H(sigma / sum(sigma)))
    s_sum = float(np.sum(svals))
    if s_sum > 1e-18:
        p = svals / s_sum
        p_pos = p[p > 1e-18]
        eff_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    else:
        eff_rank = 0.0
    norm_eff_rank = eff_rank / float(min_dim)

    # Participation ratio: (sum lambda_i)^2 / sum lambda_i^2, lambda_i = sigma_i^2
    lam = svals * svals
    lam_sum = float(np.sum(lam))
    lam_sq_sum = float(np.sum(lam * lam))
    pr = (lam_sum * lam_sum) / max(lam_sq_sum, 1e-30) if lam_sum > 1e-24 else 0.0

    rank1_sink = bool(sink_ratio > float(ratio_threshold))
    bos_sink = bool(bos_spike_ratio is not None and bos_spike_ratio > float(bos_ratio_threshold))
    sink_detected = rank1_sink or bos_sink

    if rank1_sink and bos_sink:
        diagnosis = "bos_sink_spike"
        explanation = (
            f"Massive BOS attention sink detected: sigma_1/sigma_2 = {sink_ratio:.1f}x "
            f"(>{ratio_threshold:.1f}x) and token-0 norm is {bos_spike_ratio:.1f}x median "
            f"content tokens (excess kurtosis {excess_kurtosis:.1f}). Recommend surgical "
            "rank-1 sink shaving before geometric alignment."
        )
    elif rank1_sink:
        diagnosis = "rank1_sink_spike"
        explanation = (
            f"Dominant rank-1 activation spike detected: sigma_1/sigma_2 = {sink_ratio:.1f}x "
            f"(>{ratio_threshold:.1f}x, excess kurtosis {excess_kurtosis:.1f}). "
            "A single axis absorbs most energy; shave rank-1 sink rather than ZCA whitening."
        )
    elif bos_sink:
        diagnosis = "bos_sink_spike"
        explanation = (
            f"Localized BOS token spike detected: token-0 norm is {bos_spike_ratio:.1f}x median "
            f"content tokens while bulk sigma_1/sigma_2 = {sink_ratio:.1f}x remains moderate."
        )
    elif sink_ratio > 0.4 * float(ratio_threshold) or excess_kurtosis > 20.0:
        diagnosis = "moderate_anisotropy"
        explanation = (
            f"Moderate anisotropy without catastrophic sink: sigma_1/sigma_2 = {sink_ratio:.1f}x, "
            f"excess kurtosis = {excess_kurtosis:.1f}, effective rank = {eff_rank:.1f}/{min_dim}."
        )
    else:
        diagnosis = "clean"
        explanation = (
            f"Clean, well-conditioned spectrum (like modern normalized Qwen4-class blocks): "
            f"sigma_1/sigma_2 = {sink_ratio:.2f}x, effective rank = {eff_rank:.1f}/{min_dim}, "
            f"participation ratio = {pr:.1f}."
        )

    return SinkAuditResult(
        sink_detected=sink_detected,
        rank1_sink_detected=rank1_sink,
        bos_sink_detected=bos_sink,
        sink_ratio=sink_ratio,
        sigma_1=s1,
        sigma_2=s2,
        ratio_threshold=float(ratio_threshold),
        bos_spike_ratio=bos_spike_ratio,
        excess_kurtosis=excess_kurtosis,
        max_channel_kurtosis=max_channel_kurtosis,
        effective_rank=eff_rank,
        normalized_effective_rank=norm_eff_rank,
        participation_ratio=pr,
        diagnosis=diagnosis,
        explanation=explanation,
        sink_direction=(v1 if sink_detected else None),
    )


def shave_attention_sink(
    activations: ArrayLike,
    *,
    ratio_threshold: float = 25.0,
    center: bool = False,
) -> Tuple[ArrayLike, SinkAuditResult]:
    """Surgically project out ONLY a rank-1 sink axis when ``sigma_1 / sigma_2 > ratio_threshold``.

    Leaves clean spectra untouched and preserves the natural heavy-tailed eigenspectrum
    of non-sink directions (unlike ZCA whitening).
    """
    audit = detect_sinks_and_outliers(
        activations, ratio_threshold=ratio_threshold, center=center
    )
    if not audit.rank1_sink_detected or audit.sink_direction is None:
        return activations, audit

    arr = _to_numpy_f64(activations)
    v = audit.sink_direction
    orig_shape = arr.shape
    mat = arr.reshape(-1, orig_shape[-1])
    if center:
        mean = mat.mean(axis=0, keepdims=True)
        proj = np.outer((mat - mean) @ v, v)
    else:
        proj = np.outer(mat @ v, v)
    cleaned = (mat - proj).reshape(orig_shape)
    return _restore_like(cleaned, activations), audit


__all__ = [
    "SinkAuditResult",
    "detect_sinks_and_outliers",
    "shave_attention_sink",
]

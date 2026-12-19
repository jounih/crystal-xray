"""Order-sensitivity & Lie-bracket commutator controllability probing for neural networks.

Measures how strongly swapping two sequential steps ``(A, B)`` vs. ``(B, A)`` inside a shared
prefix/suffix context perturbs internal representations across layers:

    Delta_l = h_{AB}^{(l)} - h_{BA}^{(l)}
    C_l     = ||Delta_l||_2 / sqrt(0.5 * (||h_{AB}^{(l)}||_2^2 + ||h_{BA}^{(l)}||_2^2))
    theta_l = arccos(clip(hat(h)_{AB}^{(l)} . hat(h)_{BA}^{(l)}, -1, 1))

Multi-step algorithmic reasoning (arithmetic, variable-state code, conditional guards, stack/list
state machines) is strongly non-commutative (``[op_A, op_B] != 0``), whereas independent trivia
facts are nearly commutative. Computing the Roy-Vetterli effective rank of the matrix of
commutator vectors ``Delta_l`` across pairs additionally measures how many independent
controllable directions the layer exposes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from .scanner import discover_transformer_layers


# =============================================================================
# 1. Data Structures
# =============================================================================


@dataclass(frozen=True)
class CommutatorPair:
    """Ordered ``(A, B)`` vs. ``(B, A)`` prompt pair inside a shared prefix and suffix."""

    prefix: str
    step_a: str
    step_b: str
    suffix: str
    label: str = "reasoning"
    name: str = ""
    domain: str = "general"

    @property
    def prompt_ab(self) -> str:
        return f"{self.prefix}{self.step_a}{self.step_b}{self.suffix}"

    @property
    def prompt_ba(self) -> str:
        return f"{self.prefix}{self.step_b}{self.step_a}{self.suffix}"

    @property
    def is_identity(self) -> bool:
        return self.step_a == self.step_b or self.label == "identity"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "domain": self.domain,
            "prefix": self.prefix,
            "step_a": self.step_a,
            "step_b": self.step_b,
            "suffix": self.suffix,
            "is_identity": self.is_identity,
        }


@dataclass
class PairCommutatorResult:
    """Per-pair commutator measurements across all audited layers and output logits."""

    name: str
    label: str
    domain: str
    is_identity: bool
    token_len_ab: int
    token_len_ba: int
    suffix_token_count: int
    commutator_norms: Dict[str, float]
    angles_rad: Dict[str, float]
    suffix_commutator_norms: Dict[str, float]
    suffix_angles_rad: Dict[str, float]
    logit_forward_kl: Optional[float] = None
    logit_sym_kl: Optional[float] = None
    logit_js_div: Optional[float] = None
    top1_flipped: Optional[bool] = None
    top1_token_ab: Optional[str] = None
    top1_token_ba: Optional[str] = None

    @property
    def length_diff(self) -> int:
        return abs(int(self.token_len_ab) - int(self.token_len_ba))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "domain": self.domain,
            "is_identity": bool(self.is_identity),
            "token_len_ab": int(self.token_len_ab),
            "token_len_ba": int(self.token_len_ba),
            "length_diff": int(self.length_diff),
            "suffix_token_count": int(self.suffix_token_count),
            "commutator_norms": {k: round(float(v), 6) for k, v in self.commutator_norms.items()},
            "angles_rad": {k: round(float(v), 6) for k, v in self.angles_rad.items()},
            "suffix_commutator_norms": {
                k: round(float(v), 6) for k, v in self.suffix_commutator_norms.items()
            },
            "suffix_angles_rad": {
                k: round(float(v), 6) for k, v in self.suffix_angles_rad.items()
            },
            "logit_forward_kl": (
                round(float(self.logit_forward_kl), 6)
                if self.logit_forward_kl is not None
                else None
            ),
            "logit_sym_kl": (
                round(float(self.logit_sym_kl), 6) if self.logit_sym_kl is not None else None
            ),
            "logit_js_div": (
                round(float(self.logit_js_div), 6) if self.logit_js_div is not None else None
            ),
            "top1_flipped": self.top1_flipped,
            "top1_token_ab": self.top1_token_ab,
            "top1_token_ba": self.top1_token_ba,
        }


@dataclass
class LayerCommutatorStats:
    """Aggregated commutator sensitivity, separation statistics, and effective rank for one layer."""

    layer_name: str
    layer_index: int
    mean_commutator_norm: float
    mean_angle_rad: float
    mean_suffix_commutator_norm: float
    mean_suffix_angle_rad: float
    reasoning_mean_norm: Optional[float]
    commutative_mean_norm: Optional[float]
    reasoning_mean_angle: Optional[float]
    commutative_mean_angle: Optional[float]
    reasoning_mean_suffix_norm: Optional[float]
    commutative_mean_suffix_norm: Optional[float]
    identity_max_norm: Optional[float]
    norm_ratio_reasoning_over_commutative: Optional[float]
    amplification_vs_first_layer: float
    auroc: Optional[float]
    cohens_d: Optional[float]
    permutation_p: Optional[float]
    suffix_auroc: Optional[float]
    suffix_cohens_d: Optional[float]
    effective_rank: float
    normalized_effective_rank: float
    reasoning_effective_rank: Optional[float]
    commutative_effective_rank: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        def _r(val: Optional[float], ndigits: int = 6) -> Optional[float]:
            return round(float(val), ndigits) if val is not None else None

        return {
            "layer_name": self.layer_name,
            "layer_index": int(self.layer_index),
            "mean_commutator_norm": round(float(self.mean_commutator_norm), 6),
            "mean_angle_rad": round(float(self.mean_angle_rad), 6),
            "mean_suffix_commutator_norm": round(float(self.mean_suffix_commutator_norm), 6),
            "mean_suffix_angle_rad": round(float(self.mean_suffix_angle_rad), 6),
            "reasoning_mean_norm": _r(self.reasoning_mean_norm),
            "commutative_mean_norm": _r(self.commutative_mean_norm),
            "reasoning_mean_angle": _r(self.reasoning_mean_angle),
            "commutative_mean_angle": _r(self.commutative_mean_angle),
            "reasoning_mean_suffix_norm": _r(self.reasoning_mean_suffix_norm),
            "commutative_mean_suffix_norm": _r(self.commutative_mean_suffix_norm),
            "identity_max_norm": _r(self.identity_max_norm, 9),
            "norm_ratio_reasoning_over_commutative": _r(
                self.norm_ratio_reasoning_over_commutative, 4
            ),
            "amplification_vs_first_layer": round(float(self.amplification_vs_first_layer), 4),
            "auroc": _r(self.auroc, 4),
            "cohens_d": _r(self.cohens_d, 4),
            "permutation_p": _r(self.permutation_p, 6),
            "suffix_auroc": _r(self.suffix_auroc, 4),
            "suffix_cohens_d": _r(self.suffix_cohens_d, 4),
            "effective_rank": round(float(self.effective_rank), 4),
            "normalized_effective_rank": round(float(self.normalized_effective_rank), 4),
            "reasoning_effective_rank": _r(self.reasoning_effective_rank, 4),
            "commutative_effective_rank": _r(self.commutative_effective_rank, 4),
        }


@dataclass
class ProbeCommutativityScore:
    """Per-probe commutator priority score for active probe curation and ranking."""

    index: int
    rank: int
    name: str
    label: str
    domain: str
    is_identity: bool
    priority_score: float
    mean_commutator_norm: float
    max_commutator_norm: float
    mean_angle_rad: float
    mean_suffix_commutator_norm: float
    logit_sym_kl: Optional[float]
    top1_flipped: Optional[bool]
    target_layers: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": int(self.index),
            "rank": int(self.rank),
            "name": self.name,
            "label": self.label,
            "domain": self.domain,
            "is_identity": bool(self.is_identity),
            "priority_score": round(float(self.priority_score), 6),
            "mean_commutator_norm": round(float(self.mean_commutator_norm), 6),
            "max_commutator_norm": round(float(self.max_commutator_norm), 6),
            "mean_angle_rad": round(float(self.mean_angle_rad), 6),
            "mean_suffix_commutator_norm": round(float(self.mean_suffix_commutator_norm), 6),
            "logit_sym_kl": (
                round(float(self.logit_sym_kl), 6) if self.logit_sym_kl is not None else None
            ),
            "top1_flipped": self.top1_flipped,
            "target_layers": list(self.target_layers),
        }


@dataclass
class CommutatorProfile:
    """Complete multi-layer commutator controllability profile and statistical summary."""

    model_name: str
    layer_names: List[str]
    layers: List[LayerCommutatorStats]
    pairs: List[PairCommutatorResult]
    peak_separation_layer: Optional[str]
    peak_commutator_layer: Optional[str]
    peak_effective_rank_layer: Optional[str]
    peak_auroc: Optional[float]
    peak_cohens_d: Optional[float]
    peak_permutation_p: Optional[float]
    max_effective_rank: float
    identity_max_commutator_norm: Optional[float]
    reasoning_top1_flip_rate: Optional[float]
    commutative_top1_flip_rate: Optional[float]
    identity_top1_flip_rate: Optional[float]
    reasoning_mean_logit_sym_kl: Optional[float]
    commutative_mean_logit_sym_kl: Optional[float]
    mean_token_len_reasoning: Optional[float]
    mean_token_len_commutative: Optional[float]
    max_within_pair_length_diff: int

    def layer_map(self) -> Dict[str, LayerCommutatorStats]:
        return {st.layer_name: st for st in self.layers}

    def summary(self) -> str:
        lines: List[str] = [
            f"crystal-xray commutator profile for `{self.model_name}` "
            f"({len(self.layers)} layers, {len(self.pairs)} pairs)"
        ]
        if self.peak_separation_layer is not None and self.peak_auroc is not None:
            d_txt = f"{self.peak_cohens_d:+.2f}" if self.peak_cohens_d is not None else "n/a"
            p_txt = f"{self.peak_permutation_p:.4g}" if self.peak_permutation_p is not None else "n/a"
            lines.append(
                f"- Peak Reasoning vs. Commutative Separation: `{self.peak_separation_layer}` "
                f"(AUROC={self.peak_auroc:.4f}, Cohen's d={d_txt}, perm p={p_txt})."
            )
        if self.peak_commutator_layer is not None:
            pk = self.layer_map()[self.peak_commutator_layer]
            r_txt = (
                f"{pk.reasoning_mean_norm:.4f}"
                if pk.reasoning_mean_norm is not None
                else f"{pk.mean_commutator_norm:.4f}"
            )
            lines.append(
                f"- Peak Commutator Norm: `{self.peak_commutator_layer}` (mean C={r_txt})."
            )
        if self.peak_effective_rank_layer is not None:
            lines.append(
                f"- Peak Commutator Effective Rank: `{self.peak_effective_rank_layer}` "
                f"(EffRank={self.max_effective_rank:.2f} independent directions)."
            )
        if self.reasoning_top1_flip_rate is not None or self.commutative_top1_flip_rate is not None:
            rf = (
                f"{100.0 * self.reasoning_top1_flip_rate:.1f}%"
                if self.reasoning_top1_flip_rate is not None
                else "n/a"
            )
            cf = (
                f"{100.0 * self.commutative_top1_flip_rate:.1f}%"
                if self.commutative_top1_flip_rate is not None
                else "n/a"
            )
            rkl = (
                f"{self.reasoning_mean_logit_sym_kl:.4f}"
                if self.reasoning_mean_logit_sym_kl is not None
                else "n/a"
            )
            ckl = (
                f"{self.commutative_mean_logit_sym_kl:.4f}"
                if self.commutative_mean_logit_sym_kl is not None
                else "n/a"
            )
            lines.append(
                f"- Output Logit Order Sensitivity: reasoning top-1 flip={rf} (sym KL={rkl}) "
                f"vs. commutative top-1 flip={cf} (sym KL={ckl})."
            )
        if self.identity_max_commutator_norm is not None:
            lines.append(
                f"- Identity Zero Controls: max commutator norm={self.identity_max_commutator_norm:.2e} "
                f"(max within-pair token diff={self.max_within_pair_length_diff})."
            )
        return "\n".join(lines)

    def to_markdown(self) -> str:
        out: List[str] = [
            f"# crystal-xray Commutator Profile: `{self.model_name}`",
            "",
            self.summary(),
            "",
            "## Per-Layer Commutator Sensitivity & Controllability Rank",
            "",
            "| Layer | Reasoning C | Commutative C | Ratio (R/C) | Angle R (rad) | AUROC | Cohen's d | Perm p | EffRank |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for st in self.layers:
            rc = f"{st.reasoning_mean_norm:.4f}" if st.reasoning_mean_norm is not None else "—"
            cc = f"{st.commutative_mean_norm:.4f}" if st.commutative_mean_norm is not None else "—"
            rat = (
                f"{st.norm_ratio_reasoning_over_commutative:.2f}x"
                if st.norm_ratio_reasoning_over_commutative is not None
                else "—"
            )
            ra = f"{st.reasoning_mean_angle:.4f}" if st.reasoning_mean_angle is not None else "—"
            au = f"{st.auroc:.4f}" if st.auroc is not None else "—"
            cd = f"{st.cohens_d:+.2f}" if st.cohens_d is not None else "—"
            pp = f"{st.permutation_p:.4g}" if st.permutation_p is not None else "—"
            out.append(
                f"| `{st.layer_name}` | {rc} | {cc} | {rat} | {ra} | {au} | {cd} | {pp} | {st.effective_rank:.2f} |"
            )
        return "\n".join(out)

    def to_dict(self) -> Dict[str, Any]:
        def _r(val: Optional[float], ndigits: int = 6) -> Optional[float]:
            return round(float(val), ndigits) if val is not None else None

        return {
            "model_name": self.model_name,
            "n_layers": len(self.layers),
            "n_pairs": len(self.pairs),
            "layer_names": list(self.layer_names),
            "peak_separation_layer": self.peak_separation_layer,
            "peak_commutator_layer": self.peak_commutator_layer,
            "peak_effective_rank_layer": self.peak_effective_rank_layer,
            "peak_auroc": _r(self.peak_auroc, 4),
            "peak_cohens_d": _r(self.peak_cohens_d, 4),
            "peak_permutation_p": _r(self.peak_permutation_p, 6),
            "max_effective_rank": round(float(self.max_effective_rank), 4),
            "identity_max_commutator_norm": _r(self.identity_max_commutator_norm, 9),
            "reasoning_top1_flip_rate": _r(self.reasoning_top1_flip_rate, 4),
            "commutative_top1_flip_rate": _r(self.commutative_top1_flip_rate, 4),
            "identity_top1_flip_rate": _r(self.identity_top1_flip_rate, 4),
            "reasoning_mean_logit_sym_kl": _r(self.reasoning_mean_logit_sym_kl, 6),
            "commutative_mean_logit_sym_kl": _r(self.commutative_mean_logit_sym_kl, 6),
            "mean_token_len_reasoning": _r(self.mean_token_len_reasoning, 2),
            "mean_token_len_commutative": _r(self.mean_token_len_commutative, 2),
            "max_within_pair_length_diff": int(self.max_within_pair_length_diff),
            "layers": [st.to_dict() for st in self.layers],
            "pairs": [pr.to_dict() for pr in self.pairs],
        }


# =============================================================================
# 2. Exact FP64 Commutator Geometry & Statistical Helpers
# =============================================================================


def normalized_commutator_metrics(
    h_ab: np.ndarray,
    h_ba: np.ndarray,
) -> Tuple[float, float, np.ndarray]:
    """Compute exact FP64 normalized commutator norm, angular gap (rad), and difference vector.

    Returns ``(commutator_norm, angle_rad, delta_vec)`` with exact ``0.0`` when ``h_ab == h_ba``.
    """
    a = np.asarray(h_ab, dtype=np.float64).reshape(-1)
    b = np.asarray(h_ba, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"Mismatched hidden state shapes: {a.shape} vs {b.shape}")
    delta = a - b
    diff_norm = float(np.linalg.norm(delta))
    if diff_norm == 0.0:
        return 0.0, 0.0, delta

    na2 = float(np.dot(a, a))
    nb2 = float(np.dot(b, b))
    rms_norm = math.sqrt(0.5 * (na2 + nb2))
    c_norm = diff_norm / rms_norm if rms_norm > 1e-18 else 0.0

    na = math.sqrt(na2)
    nb = math.sqrt(nb2)
    if na > 1e-18 and nb > 1e-18:
        cos_val = float(np.clip(float(np.dot(a, b)) / (na * nb), -1.0, 1.0))
        angle = float(math.acos(cos_val))
    else:
        angle = 0.0
    return float(c_norm), angle, delta


def effective_commutator_rank(deltas: np.ndarray) -> Tuple[float, float]:
    """Roy-Vetterli effective rank ``exp(H(sigma / sum(sigma)))`` of commutator matrix ``(N, D)``.

    Returns ``(eff_rank, normalized_eff_rank)`` in ``[0, min(N, D)]`` and ``[0, 1]``.
    """
    mat = np.asarray(deltas, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        return 0.0, 0.0
    min_dim = min(mat.shape)
    svals = np.linalg.svd(mat, compute_uv=False)
    s_sum = float(np.sum(svals))
    if s_sum <= 1e-15:
        return 0.0, 0.0
    p = svals / s_sum
    p_pos = p[p > 1e-18]
    eff_rank = float(math.exp(-float(np.sum(p_pos * np.log(p_pos)))))
    norm_eff = eff_rank / float(min_dim) if min_dim > 0 else 0.0
    return eff_rank, float(np.clip(norm_eff, 0.0, 1.0))


def compute_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Exact Mann-Whitney rank-based AUROC in ``[0, 1]`` with exact ``0.5`` tie handling."""
    pos = np.asarray(pos_scores, dtype=np.float64).reshape(-1)
    neg = np.asarray(neg_scores, dtype=np.float64).reshape(-1)
    if pos.size == 0 or neg.size == 0:
        raise ValueError("Both positive and negative score groups must be non-empty")
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0)) + 0.5 * float(np.sum(diff == 0.0))
    return wins / float(pos.size * neg.size)


def compute_cohens_d(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Unbiased pooled-SD Cohen's ``d`` comparing positive minus negative group means."""
    pos = np.asarray(pos_scores, dtype=np.float64).reshape(-1)
    neg = np.asarray(neg_scores, dtype=np.float64).reshape(-1)
    if pos.size == 0 or neg.size == 0:
        raise ValueError("Both positive and negative score groups must be non-empty")
    mean_diff = float(np.mean(pos) - np.mean(neg))
    if abs(mean_diff) == 0.0:
        return 0.0
    n1, n2 = pos.size, neg.size
    if n1 + n2 <= 2:
        sd = float(np.std(np.concatenate([pos, neg])))
        return mean_diff / sd if sd > 1e-15 else math.copysign(float("inf"), mean_diff)
    v1 = float(np.var(pos, ddof=1)) if n1 > 1 else 0.0
    v2 = float(np.var(neg, ddof=1)) if n2 > 1 else 0.0
    pooled_var = ((n1 - 1) * v1 + (n2 - 1) * v2) / float(n1 + n2 - 2)
    pooled_sd = math.sqrt(max(pooled_var, 0.0))
    if pooled_sd <= 1e-15:
        return 0.0 if abs(mean_diff) <= 1e-15 else math.copysign(1e6, mean_diff)
    return mean_diff / pooled_sd


def compute_permutation_pvalue(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
    *,
    n_permutations: int = 10000,
    seed: int = 0,
    alternative: str = "greater",
) -> float:
    """Seeded permutation p-value for the difference in group means ``mean(pos) - mean(neg)``."""
    pos = np.asarray(pos_scores, dtype=np.float64).reshape(-1)
    neg = np.asarray(neg_scores, dtype=np.float64).reshape(-1)
    if pos.size == 0 or neg.size == 0:
        raise ValueError("Both positive and negative score groups must be non-empty")
    combined = np.concatenate([pos, neg])
    n_pos = pos.size
    n_tot = combined.size
    obs = float(np.mean(pos) - np.mean(neg))

    rng = np.random.default_rng(int(seed))
    n_perm = max(1, int(n_permutations))
    # Vectorized chunked permutation draws for fast exact Monte Carlo p-values
    exceed = 0
    chunk = min(n_perm, 2000)
    done = 0
    total_sum = float(np.sum(combined))
    while done < n_perm:
        b = min(chunk, n_perm - done)
        # Random keys -> argpartition selects n_pos items without replacement per row
        keys = rng.random((b, n_tot))
        idx = np.argpartition(keys, kth=n_pos - 1, axis=1)[:, :n_pos]
        pos_sums = np.sum(combined[idx], axis=1)
        perm_diffs = (pos_sums / float(n_pos)) - ((total_sum - pos_sums) / float(n_tot - n_pos))
        if alternative == "greater":
            exceed += int(np.sum(perm_diffs >= obs - 1e-15))
        elif alternative == "two-sided":
            exceed += int(np.sum(np.abs(perm_diffs) >= abs(obs) - 1e-15))
        else:
            raise ValueError(f"Unsupported alternative: {alternative!r}")
        done += b

    return float((exceed + 1) / (n_perm + 1))


def _logit_divergences(
    logits_ab: np.ndarray,
    logits_ba: np.ndarray,
) -> Tuple[float, float, float, bool, int, int]:
    """Compute exact FP64 forward KL, symmetric KL, JS divergence, and top-1 flip."""
    za = np.asarray(logits_ab, dtype=np.float64).reshape(-1)
    zb = np.asarray(logits_ba, dtype=np.float64).reshape(-1)
    top_a = int(np.argmax(za))
    top_b = int(np.argmax(zb))
    if np.array_equal(za, zb):
        return 0.0, 0.0, 0.0, False, top_a, top_b

    za_s = za - float(np.max(za))
    zb_s = zb - float(np.max(zb))
    log_pa = za_s - math.log(float(np.sum(np.exp(za_s))))
    log_pb = zb_s - math.log(float(np.sum(np.exp(zb_s))))
    pa = np.exp(log_pa)
    pb = np.exp(log_pb)

    kl_ab = max(0.0, float(np.sum(pa * (log_pa - log_pb))))
    kl_ba = max(0.0, float(np.sum(pb * (log_pb - log_pa))))
    sym_kl = 0.5 * (kl_ab + kl_ba)

    pm = 0.5 * (pa + pb)
    log_pm = np.log(np.maximum(pm, 1e-300))
    js = max(0.0, 0.5 * float(np.sum(pa * (log_pa - log_pm)) + np.sum(pb * (log_pb - log_pm))))
    return kl_ab, sym_kl, js, bool(top_a != top_b), top_a, top_b


# =============================================================================
# 3. Tokenization & Forward Hook Extraction Helpers
# =============================================================================


def _infer_model_device(model: nn.Module, device: Optional[Union[str, torch.device]]) -> torch.device:
    if device is not None:
        return torch.device(device)
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device("cpu")


def _extract_first_tensor(obj: Any) -> Optional[Tensor]:
    if isinstance(obj, Tensor):
        return obj
    if isinstance(obj, (tuple, list)):
        for item in obj:
            if isinstance(item, Tensor):
                return item
    return None


def _extract_logits_tensor(obj: Any) -> Optional[Tensor]:
    if isinstance(obj, Tensor):
        return obj
    if hasattr(obj, "logits") and isinstance(obj.logits, Tensor):
        return obj.logits
    if isinstance(obj, (tuple, list)) and len(obj) > 0 and isinstance(obj[0], Tensor):
        return obj[0]
    return None


def _tokenize_to_ids(
    tokenizer: Any,
    text: str,
    *,
    add_special_tokens: bool = True,
) -> List[int]:
    """Tokenize ``text`` into a 1D list of integer token IDs for HF or custom callables."""
    if callable(tokenizer):
        try:
            enc = tokenizer(text, add_special_tokens=add_special_tokens, return_tensors="pt")
        except TypeError:
            try:
                enc = tokenizer(text, add_special_tokens=add_special_tokens)
            except TypeError:
                enc = tokenizer(text)
    elif hasattr(tokenizer, "encode"):
        try:
            enc = tokenizer.encode(text, add_special_tokens=add_special_tokens)
        except TypeError:
            enc = tokenizer.encode(text)
    else:
        raise TypeError("tokenizer must be callable or provide an .encode(text) method")

    if isinstance(enc, dict) or hasattr(enc, "__getitem__") and not isinstance(
        enc, (list, tuple, np.ndarray, Tensor)
    ):
        ids = enc["input_ids"]
    else:
        ids = enc

    if isinstance(ids, Tensor):
        arr = ids.detach().cpu().reshape(-1).tolist()
        return [int(x) for x in arr]
    if isinstance(ids, np.ndarray):
        return [int(x) for x in ids.reshape(-1).tolist()]
    if isinstance(ids, (list, tuple)):
        if len(ids) > 0 and isinstance(ids[0], (list, tuple)):
            return [int(x) for x in ids[0]]
        return [int(x) for x in ids]
    raise ValueError(f"Unsupported tokenizer output type: {type(ids)!r}")


def _decode_token(tokenizer: Any, token_id: int) -> str:
    decode_fn = getattr(tokenizer, "decode", None)
    if callable(decode_fn):
        try:
            return str(decode_fn([int(token_id)]))
        except Exception:
            pass
    return str(int(token_id))


def _common_suffix_token_count(
    ids_ab: Sequence[int],
    ids_ba: Sequence[int],
    suffix_text: str,
    tokenizer: Any,
) -> int:
    """Count aligned trailing suffix tokens shared by AB and BA (at least 1)."""
    max_common = 0
    lim = min(len(ids_ab), len(ids_ba))
    while max_common < lim and ids_ab[-1 - max_common] == ids_ba[-1 - max_common]:
        max_common += 1
    if not suffix_text:
        return 1
    try:
        suf_ids = _tokenize_to_ids(tokenizer, suffix_text, add_special_tokens=False)
        target = max(1, len(suf_ids))
    except Exception:
        target = 1
    return max(1, min(target, max_common if max_common > 0 else 1, lim))


def _run_ids_forward(model: nn.Module, input_ids: Tensor) -> Any:
    """Run forward pass with ``input_ids`` (HF keyword args when accepted, positional fallback)."""
    import inspect

    try:
        sig = inspect.signature(model.forward)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if "input_ids" in params or has_var_kw:
            if "use_cache" in params:
                return model(input_ids=input_ids, use_cache=False)
            return model(input_ids=input_ids)
    except (TypeError, ValueError):
        pass
    return model(input_ids)


def _extract_pair_states(
    model: nn.Module,
    named_modules: Dict[str, nn.Module],
    target_layers: Sequence[str],
    ids_ab: Sequence[int],
    ids_ba: Sequence[int],
    suffix_tokens: int,
    device: torch.device,
) -> Tuple[
    Dict[str, Tuple[np.ndarray, np.ndarray]],
    Dict[str, Tuple[np.ndarray, np.ndarray]],
    Optional[Tuple[np.ndarray, np.ndarray]],
]:
    """Capture final-token states, suffix-mean states, and optional final-token logits for (AB, BA).

    When ``len(ids_ab) == len(ids_ba)``, runs both prompts as a zero-padding batch of size 2;
    otherwise runs them separately as unpadded batch-1 passes to avoid any padding drift.
    """
    final_ab: Dict[str, np.ndarray] = {}
    final_ba: Dict[str, np.ndarray] = {}
    suf_ab: Dict[str, np.ndarray] = {}
    suf_ba: Dict[str, np.ndarray] = {}
    logits_ab: Optional[np.ndarray] = None
    logits_ba: Optional[np.ndarray] = None

    same_len = len(ids_ab) == len(ids_ba)

    def _run_capture(
        batch_ids: Tensor,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Optional[np.ndarray]]:
        cap_final: Dict[str, np.ndarray] = {}
        cap_suf: Dict[str, np.ndarray] = {}
        handles: List[Any] = []
        try:
            for ln in target_layers:
                def _make_hook(layer_key: str) -> Callable[..., None]:
                    def _hook(_m: nn.Module, _inp: Any, out: Any) -> None:
                        t = _extract_first_tensor(out)
                        if t is None or layer_key in cap_final:
                            return
                        tf = t.detach().cpu().to(dtype=torch.float64)
                        if tf.ndim == 3:
                            k_s = min(int(suffix_tokens), int(tf.shape[1]))
                            cap_final[layer_key] = tf[:, -1, :].numpy()
                            cap_suf[layer_key] = tf[:, -k_s:, :].mean(dim=1).numpy()
                        elif tf.ndim == 2:
                            # Models that emit (B, D) directly
                            arr = tf.numpy()
                            cap_final[layer_key] = arr
                            cap_suf[layer_key] = arr
                        elif tf.ndim == 1:
                            arr = tf.unsqueeze(0).numpy()
                            cap_final[layer_key] = arr
                            cap_suf[layer_key] = arr

                    return _hook

                handles.append(named_modules[ln].register_forward_hook(_make_hook(ln)))

            out = _run_ids_forward(model, batch_ids)
        finally:
            for h in handles:
                h.remove()

        raw_logits = _extract_logits_tensor(out)
        cap_logits: Optional[np.ndarray] = None
        if raw_logits is not None and raw_logits.ndim in (2, 3):
            lf = raw_logits.detach().cpu().to(dtype=torch.float64)
            cap_logits = lf[:, -1, :].numpy() if lf.ndim == 3 else lf.numpy()
        return cap_final, cap_suf, cap_logits

    if same_len:
        batch = torch.tensor([list(ids_ab), list(ids_ba)], dtype=torch.long, device=device)
        cf, cs, cl = _run_capture(batch)
        for ln in target_layers:
            if ln in cf:
                final_ab[ln] = cf[ln][0]
                final_ba[ln] = cf[ln][1]
                suf_ab[ln] = cs[ln][0]
                suf_ba[ln] = cs[ln][1]
        if cl is not None and cl.shape[0] == 2:
            logits_ab = cl[0]
            logits_ba = cl[1]
    else:
        t_ab = torch.tensor([list(ids_ab)], dtype=torch.long, device=device)
        t_ba = torch.tensor([list(ids_ba)], dtype=torch.long, device=device)
        cf_a, cs_a, cl_a = _run_capture(t_ab)
        cf_b, cs_b, cl_b = _run_capture(t_ba)
        for ln in target_layers:
            if ln in cf_a and ln in cf_b:
                final_ab[ln] = cf_a[ln][0]
                final_ba[ln] = cf_b[ln][0]
                suf_ab[ln] = cs_a[ln][0]
                suf_ba[ln] = cs_b[ln][0]
        if cl_a is not None and cl_b is not None:
            logits_ab = cl_a[0]
            logits_ba = cl_b[0]

    final_pairs = {ln: (final_ab[ln], final_ba[ln]) for ln in target_layers if ln in final_ab}
    suf_pairs = {ln: (suf_ab[ln], suf_ba[ln]) for ln in target_layers if ln in suf_ab}
    logit_pair = (logits_ab, logits_ba) if (logits_ab is not None and logits_ba is not None) else None
    return final_pairs, suf_pairs, logit_pair


# =============================================================================
# 4. Built-In Strictly Length-Matched Commutator Suite
# =============================================================================


def make_builtin_commutator_suite() -> List[CommutatorPair]:
    """Return a clean, length-matched 28-pair commutator benchmark suite.

    Contains:
      - 12 non-commutative reasoning pairs across 4 domains:
        arithmetic (3), variable-state code (3), logical conditionals (3), spatial/stack ops (3).
      - 12 length-matched commutative independent-fact trivia pairs using parallel syntax.
      - 4 pure-identity zero controls (``step_a == step_b``) verifying exact ``0.0`` commutator.

    None of the steps embed ordering adverbs like "First"/"Then" so ``(A, B)`` and ``(B, A)``
    are equally grammatical and differ strictly in operator/fact order.
    """
    reasoning: List[CommutatorPair] = [
        # --- Arithmetic (3; distinct single-digit AB vs BA answers) ---
        CommutatorPair(
            name="arith_add_mul",
            label="reasoning",
            domain="arithmetic",
            prefix="Start with x = 2. Apply these two steps in order: ",
            step_a="add 1 to x; ",
            step_b="multiply x by 3; ",
            suffix="what is the final digit of x?\nAnswer: ",
        ),
        CommutatorPair(
            name="arith_sub_mul",
            label="reasoning",
            domain="arithmetic",
            prefix="Start with x = 5. Apply these two steps in order: ",
            step_a="subtract 2 from x; ",
            step_b="multiply x by 2; ",
            suffix="what is the final value of x?\nAnswer: ",
        ),
        CommutatorPair(
            name="arith_div_add",
            label="reasoning",
            domain="arithmetic",
            prefix="Start with x = 4. Apply these two steps in order: ",
            step_a="divide x by 2; ",
            step_b="add 6 to x; ",
            suffix="what is the final value of x?\nAnswer: ",
        ),
        # --- Variable-state code (3; distinct single-digit AB vs BA answers) ---
        CommutatorPair(
            name="code_assign_dep",
            label="reasoning",
            domain="code",
            prefix="Start with x = 2, y = 5. Run these two lines: ",
            step_a="x = 6; ",
            step_b="y = x + 1; ",
            suffix="what is the final value of y?\nAnswer: ",
        ),
        CommutatorPair(
            name="code_copy_overwrite",
            label="reasoning",
            domain="code",
            prefix="Start with a = 3, b = 8. Run these two lines: ",
            step_a="a = b; ",
            step_b="b = 1; ",
            suffix="what is the final value of a?\nAnswer: ",
        ),
        CommutatorPair(
            name="code_add_scale",
            label="reasoning",
            domain="code",
            prefix="Start with n = 1, m = 2. Run these two lines: ",
            step_a="n = n + 3; ",
            step_b="m = n * 2; ",
            suffix="what is the final value of m?\nAnswer: ",
        ),
        # --- Logical conditionals (3; distinct single-digit AB vs BA answers) ---
        CommutatorPair(
            name="logic_flag_guard",
            label="reasoning",
            domain="logic",
            prefix="Start with flag = false, score = 5. Apply in order: ",
            step_a="set flag to true; ",
            step_b="if flag is true set score to 0; ",
            suffix="what is the final value of score?\nAnswer: ",
        ),
        CommutatorPair(
            name="logic_lock_code",
            label="reasoning",
            domain="logic",
            prefix="Start with lock = open, code = 1. Apply in order: ",
            step_a="set lock to closed; ",
            step_b="if lock is open set code to 8; ",
            suffix="what is the final value of code?\nAnswer: ",
        ),
        CommutatorPair(
            name="logic_level_bonus",
            label="reasoning",
            domain="logic",
            prefix="Start with level = 1, coin = 2. Apply in order: ",
            step_a="raise level to 5; ",
            step_b="if level exceeds 3 set coin to 9; ",
            suffix="what is the final value of coin?\nAnswer: ",
        ),
        # --- Spatial / stack / list operations (3; distinct single-digit AB vs BA answers) ---
        CommutatorPair(
            name="stack_push_pop",
            label="reasoning",
            domain="stack",
            prefix="Start with stack [1, 2]. Apply these steps in order: ",
            step_a="push 7 onto stack; ",
            step_b="pop the top item; ",
            suffix="what is the top item of stack?\nAnswer: ",
        ),
        CommutatorPair(
            name="list_reverse_append",
            label="reasoning",
            domain="stack",
            prefix="Start with list [1, 2, 3]. Apply these steps in order: ",
            step_a="reverse the list; ",
            step_b="append 9 to the end; ",
            suffix="what is the last item of list?\nAnswer: ",
        ),
        CommutatorPair(
            name="spatial_shift_double",
            label="reasoning",
            domain="spatial",
            prefix="Start at point x = 1. Apply these moves in order: ",
            step_a="shift x by +2; ",
            step_b="double x to 2*x; ",
            suffix="what is the final x coordinate?\nAnswer: ",
        ),
    ]

    commutative: List[CommutatorPair] = [
        CommutatorPair(
            name="trivia_polygons",
            label="commutative",
            domain="trivia",
            prefix="Reference sheet #1. Read these two facts in order: ",
            step_a="a flat triangle always has 3 sides; ",
            step_b="a flat hexagon always has 6 sides; ",
            suffix="how many sides does a triangle have?\nAnswer: ",
        ),
        CommutatorPair(
            name="trivia_strings",
            label="commutative",
            domain="trivia",
            prefix="Reference sheet #2. Read these two facts in order: ",
            step_a="a concert violin usually has 4 strings; ",
            step_b="a standard guitar usually has 6 strings; ",
            suffix="how many strings does a guitar have?\nAnswer: ",
        ),
        CommutatorPair(
            name="trivia_animals_legs",
            label="commutative",
            domain="trivia",
            prefix="Reference sheet #3. Read these two facts in order: ",
            step_a="an adult honeybee always has 6 legs; ",
            step_b="a giant octopus always has 8 arms; ",
            suffix="how many legs does a honeybee have?\nAnswer: ",
        ),
        CommutatorPair(
            name="trivia_calendar",
            label="commutative",
            domain="trivia",
            prefix="Reference sheet #4. Read these two facts in order: ",
            step_a="one standard week always has 7 days; ",
            step_b="one calendar year always has 4 seasons; ",
            suffix="how many seasons does one year have?\nAnswer: ",
        ),
        CommutatorPair(
            name="trivia_planets_rank",
            label="commutative",
            domain="trivia",
            prefix="Reference sheet #5. Read these two facts in order: ",
            step_a="Earth is orbit number 3 from Sun; ",
            step_b="Jupiter is orbit number 5 from Sun; ",
            suffix="what orbit number is Earth from Sun?\nAnswer: ",
        ),
        CommutatorPair(
            name="trivia_chemistry_num",
            label="commutative",
            domain="trivia",
            prefix="Reference sheet #6. Read these two facts in order: ",
            step_a="a helium atom always has 2 protons; ",
            step_b="a carbon atom always has 6 protons; ",
            suffix="how many protons does carbon have?\nAnswer: ",
        ),
        CommutatorPair(
            name="trivia_freezing_point",
            label="commutative",
            domain="trivia",
            prefix="Reference sheet #7. Note these two facts in order: ",
            step_a="pure water freezes at 0 degrees Celsius; ",
            step_b="normal human hands each have 5 fingers; ",
            suffix="at what Celsius does pure water freeze?\nAnswer: ",
        ),
        CommutatorPair(
            name="trivia_games_faces",
            label="commutative",
            domain="trivia",
            prefix="Reference sheet #8. Note these two facts in order: ",
            step_a="a standard cube die has 6 faces; ",
            step_b="a standard coin flip has 2 sides; ",
            suffix="how many sides does a coin have?\nAnswer: ",
        ),
        CommutatorPair(
            name="trivia_music_notes",
            label="commutative",
            domain="trivia",
            prefix="Reference sheet #9. Note these two facts in order: ",
            step_a="a major diatonic scale has 7 notes; ",
            step_b="a string quartet group has 4 players; ",
            suffix="how many notes does a scale have?\nAnswer: ",
        ),
        CommutatorPair(
            name="trivia_sports_bases",
            label="commutative",
            domain="trivia",
            prefix="Reference sheet #1. Note these two facts in order: ",
            step_a="a baseball infield diamond has 4 bases; ",
            step_b="a regulation soccer team has 1 keeper; ",
            suffix="how many keepers does a team have?\nAnswer: ",
        ),
        CommutatorPair(
            name="trivia_solar_moons",
            label="commutative",
            domain="trivia",
            prefix="Reference sheet #2. Note these two facts in order: ",
            step_a="planet Earth orbits with 1 natural moon; ",
            step_b="planet Mars orbits with 2 tiny moons; ",
            suffix="how many moons orbit planet Earth?\nAnswer: ",
        ),
        CommutatorPair(
            name="trivia_continents",
            label="commutative",
            domain="trivia",
            prefix="Reference sheet #3. Note these two facts in order: ",
            step_a="planet Earth has 7 major land continents; ",
            step_b="planet Earth has 5 named world oceans; ",
            suffix="how many world oceans does Earth have?\nAnswer: ",
        ),
    ]

    identity: List[CommutatorPair] = [
        CommutatorPair(
            name="identity_arith",
            label="identity",
            domain="identity",
            prefix="Start with x = 2. Apply these two steps in order: ",
            step_a="add 1 to x; ",
            step_b="add 1 to x; ",
            suffix="what is the final value of x?\nAnswer: ",
        ),
        CommutatorPair(
            name="identity_code",
            label="identity",
            domain="identity",
            prefix="Start with x = 2, y = 5. Run these two lines: ",
            step_a="x = x + 1; ",
            step_b="x = x + 1; ",
            suffix="what is the final value of x?\nAnswer: ",
        ),
        CommutatorPair(
            name="identity_logic",
            label="identity",
            domain="identity",
            prefix="Start with flag = false, score = 5. Apply in order: ",
            step_a="set flag to true; ",
            step_b="set flag to true; ",
            suffix="what is the final value of score?\nAnswer: ",
        ),
        CommutatorPair(
            name="identity_trivia",
            label="identity",
            domain="identity",
            prefix="Reference sheet #1. Read these two facts in order: ",
            step_a="a flat triangle always has 3 sides; ",
            step_b="a flat triangle always has 3 sides; ",
            suffix="how many sides does a triangle have?\nAnswer: ",
        ),
    ]

    return reasoning + commutative + identity


# =============================================================================
# 5. Main Public API: Commutator Profile & Probe Scorer
# =============================================================================


@torch.no_grad()
def compute_commutator_profile(
    model: nn.Module,
    tokenizer: Any,
    pairs: Sequence[CommutatorPair],
    *,
    layers: Optional[Sequence[str]] = None,
    device: Optional[Union[str, torch.device]] = None,
    n_permutations: int = 10000,
    permutation_seed: int = 0,
    model_name: Optional[str] = None,
) -> CommutatorProfile:
    """Measure per-layer Lie-bracket order sensitivity ``[A, B]`` across a suite of pairs.

    Extracts post-suffix final-token and suffix-mean hidden states ``h_{AB}^{(l)}``, ``h_{BA}^{(l)}``
    for each pair and layer, then computes:
      - Normalized commutator norm ``C_l``,
      - Angular commutator gap ``theta_l`` (radians),
      - Effective commutator rank (Roy-Vetterli ``EffRank`` of the matrix of difference vectors),
      - Reasoning vs. commutative separation (AUROC, pooled-SD Cohen's ``d``, permutation ``p``),
      - Output logit forward/symmetric KL, JS divergence, and top-1 prediction flip rate.
    """
    if not pairs:
        raise ValueError("pairs must contain at least one CommutatorPair")

    named = dict(model.named_modules())
    target_layers = list(layers) if layers is not None else discover_transformer_layers(model)
    if not target_layers:
        raise ValueError("No scannable layers found in model; pass explicit layers=[...]")
    for ln in target_layers:
        if ln not in named:
            raise KeyError(f"Layer {ln!r} not found in model")

    run_device = _infer_model_device(model, device)
    m_name = (
        model_name
        or getattr(getattr(model, "config", None), "_name_or_path", None)
        or type(model).__name__
    )

    was_training = model.training
    model.eval()

    pair_results: List[PairCommutatorResult] = []
    # Collect difference vectors per layer for effective rank calculations
    deltas_by_layer: Dict[str, List[np.ndarray]] = {ln: [] for ln in target_layers}
    deltas_reasoning: Dict[str, List[np.ndarray]] = {ln: [] for ln in target_layers}
    deltas_commutative: Dict[str, List[np.ndarray]] = {ln: [] for ln in target_layers}

    try:
        for idx, pair in enumerate(pairs):
            p_name = pair.name or f"pair_{idx}"
            ids_ab = _tokenize_to_ids(tokenizer, pair.prompt_ab, add_special_tokens=True)
            ids_ba = _tokenize_to_ids(tokenizer, pair.prompt_ba, add_special_tokens=True)
            if not ids_ab or not ids_ba:
                raise ValueError(f"Tokenizer returned empty sequence for pair {p_name!r}")

            suf_count = _common_suffix_token_count(ids_ab, ids_ba, pair.suffix, tokenizer)
            final_states, suf_states, logit_pair = _extract_pair_states(
                model,
                named,
                target_layers,
                ids_ab,
                ids_ba,
                suf_count,
                run_device,
            )

            c_norms: Dict[str, float] = {}
            c_angles: Dict[str, float] = {}
            sc_norms: Dict[str, float] = {}
            sc_angles: Dict[str, float] = {}

            for ln in target_layers:
                if ln not in final_states:
                    continue
                h_ab, h_ba = final_states[ln]
                c_val, ang, delta = normalized_commutator_metrics(h_ab, h_ba)
                c_norms[ln] = c_val
                c_angles[ln] = ang

                sh_ab, sh_ba = suf_states[ln]
                sc_val, sang, _ = normalized_commutator_metrics(sh_ab, sh_ba)
                sc_norms[ln] = sc_val
                sc_angles[ln] = sang

                if not pair.is_identity:
                    deltas_by_layer[ln].append(delta)
                    if pair.label in ("reasoning", "non_commutative"):
                        deltas_reasoning[ln].append(delta)
                    elif pair.label == "commutative":
                        deltas_commutative[ln].append(delta)

            fwd_kl: Optional[float] = None
            sym_kl: Optional[float] = None
            js_div: Optional[float] = None
            flipped: Optional[bool] = None
            tok_ab: Optional[str] = None
            tok_ba: Optional[str] = None
            if logit_pair is not None:
                z_ab, z_ba = logit_pair
                fwd_kl, sym_kl, js_div, flipped, tid_ab, tid_ba = _logit_divergences(z_ab, z_ba)
                tok_ab = _decode_token(tokenizer, tid_ab)
                tok_ba = _decode_token(tokenizer, tid_ba)

            pair_results.append(
                PairCommutatorResult(
                    name=p_name,
                    label=pair.label,
                    domain=pair.domain,
                    is_identity=pair.is_identity,
                    token_len_ab=len(ids_ab),
                    token_len_ba=len(ids_ba),
                    suffix_token_count=suf_count,
                    commutator_norms=c_norms,
                    angles_rad=c_angles,
                    suffix_commutator_norms=sc_norms,
                    suffix_angles_rad=sc_angles,
                    logit_forward_kl=fwd_kl,
                    logit_sym_kl=sym_kl,
                    logit_js_div=js_div,
                    top1_flipped=flipped,
                    top1_token_ab=tok_ab,
                    top1_token_ba=tok_ba,
                )
            )
    finally:
        if was_training:
            model.train()

    captured_layers = [ln for ln in target_layers if any(ln in pr.commutator_norms for pr in pair_results)]
    if not captured_layers:
        raise RuntimeError("Forward hooks captured zero layer activations during commutator profiling")

    reasoning_prs = [pr for pr in pair_results if (not pr.is_identity) and pr.label in ("reasoning", "non_commutative")]
    comm_prs = [pr for pr in pair_results if (not pr.is_identity) and pr.label == "commutative"]
    id_prs = [pr for pr in pair_results if pr.is_identity]
    non_id_prs = [pr for pr in pair_results if not pr.is_identity]

    # Reference first-layer mean commutator norm for depth amplification tracking
    first_ln = captured_layers[0]
    first_vals = [pr.commutator_norms[first_ln] for pr in (non_id_prs or pair_results) if first_ln in pr.commutator_norms]
    baseline_l0 = float(np.mean(first_vals)) if first_vals else 0.0

    layer_stats: List[LayerCommutatorStats] = []
    for l_idx, ln in enumerate(captured_layers):
        all_norms = [pr.commutator_norms[ln] for pr in (non_id_prs or pair_results) if ln in pr.commutator_norms]
        all_angles = [pr.angles_rad[ln] for pr in (non_id_prs or pair_results) if ln in pr.angles_rad]
        all_snorms = [
            pr.suffix_commutator_norms[ln] for pr in (non_id_prs or pair_results) if ln in pr.suffix_commutator_norms
        ]
        all_sangles = [
            pr.suffix_angles_rad[ln] for pr in (non_id_prs or pair_results) if ln in pr.suffix_angles_rad
        ]

        mean_c = float(np.mean(all_norms)) if all_norms else 0.0
        mean_a = float(np.mean(all_angles)) if all_angles else 0.0
        mean_sc = float(np.mean(all_snorms)) if all_snorms else 0.0
        mean_sa = float(np.mean(all_sangles)) if all_sangles else 0.0

        r_norms = [pr.commutator_norms[ln] for pr in reasoning_prs if ln in pr.commutator_norms]
        c_norms_cls = [pr.commutator_norms[ln] for pr in comm_prs if ln in pr.commutator_norms]
        r_angles = [pr.angles_rad[ln] for pr in reasoning_prs if ln in pr.angles_rad]
        c_angles_cls = [pr.angles_rad[ln] for pr in comm_prs if ln in pr.angles_rad]
        r_snorms = [pr.suffix_commutator_norms[ln] for pr in reasoning_prs if ln in pr.suffix_commutator_norms]
        c_snorms = [pr.suffix_commutator_norms[ln] for pr in comm_prs if ln in pr.suffix_commutator_norms]
        id_norms = [pr.commutator_norms[ln] for pr in id_prs if ln in pr.commutator_norms]

        r_mean = float(np.mean(r_norms)) if r_norms else None
        c_mean = float(np.mean(c_norms_cls)) if c_norms_cls else None
        r_ang_m = float(np.mean(r_angles)) if r_angles else None
        c_ang_m = float(np.mean(c_angles_cls)) if c_angles_cls else None
        r_smean = float(np.mean(r_snorms)) if r_snorms else None
        c_smean = float(np.mean(c_snorms)) if c_snorms else None
        id_max = float(np.max(id_norms)) if id_norms else None

        ratio_rc: Optional[float] = None
        if r_mean is not None and c_mean is not None:
            ratio_rc = (r_mean / c_mean) if c_mean > 1e-12 else (1.0 if r_mean <= 1e-12 else float("inf"))

        amp = (mean_c / baseline_l0) if baseline_l0 > 1e-12 else (1.0 if mean_c <= 1e-12 else 0.0)

        auroc: Optional[float] = None
        cd: Optional[float] = None
        perm_p: Optional[float] = None
        s_auroc: Optional[float] = None
        s_cd: Optional[float] = None
        if r_norms and c_norms_cls:
            auroc = compute_auroc(r_norms, c_norms_cls)
            cd = compute_cohens_d(r_norms, c_norms_cls)
            perm_p = compute_permutation_pvalue(
                r_norms,
                c_norms_cls,
                n_permutations=n_permutations,
                seed=permutation_seed + l_idx,
                alternative="greater",
            )
            if r_snorms and c_snorms:
                s_auroc = compute_auroc(r_snorms, c_snorms)
                s_cd = compute_cohens_d(r_snorms, c_snorms)

        if deltas_by_layer[ln]:
            eff_r, norm_eff_r = effective_commutator_rank(np.stack(deltas_by_layer[ln], axis=0))
        else:
            eff_r, norm_eff_r = 0.0, 0.0

        r_eff: Optional[float] = None
        if deltas_reasoning[ln]:
            r_eff, _ = effective_commutator_rank(np.stack(deltas_reasoning[ln], axis=0))
        c_eff: Optional[float] = None
        if deltas_commutative[ln]:
            c_eff, _ = effective_commutator_rank(np.stack(deltas_commutative[ln], axis=0))

        layer_stats.append(
            LayerCommutatorStats(
                layer_name=ln,
                layer_index=l_idx,
                mean_commutator_norm=mean_c,
                mean_angle_rad=mean_a,
                mean_suffix_commutator_norm=mean_sc,
                mean_suffix_angle_rad=mean_sa,
                reasoning_mean_norm=r_mean,
                commutative_mean_norm=c_mean,
                reasoning_mean_angle=r_ang_m,
                commutative_mean_angle=c_ang_m,
                reasoning_mean_suffix_norm=r_smean,
                commutative_mean_suffix_norm=c_smean,
                identity_max_norm=id_max,
                norm_ratio_reasoning_over_commutative=ratio_rc,
                amplification_vs_first_layer=amp,
                auroc=auroc,
                cohens_d=cd,
                permutation_p=perm_p,
                suffix_auroc=s_auroc,
                suffix_cohens_d=s_cd,
                effective_rank=eff_r,
                normalized_effective_rank=norm_eff_r,
                reasoning_effective_rank=r_eff,
                commutative_effective_rank=c_eff,
            )
        )

    # Peak summaries
    sep_candidates = [st for st in layer_stats if st.auroc is not None]
    if sep_candidates:
        best_sep = max(
            sep_candidates,
            key=lambda st: (
                float(st.auroc or 0.0),
                float(st.cohens_d if st.cohens_d is not None and math.isfinite(st.cohens_d) else 0.0),
                float((st.reasoning_mean_norm or 0.0) - (st.commutative_mean_norm or 0.0)),
            ),
        )
        peak_sep_layer: Optional[str] = best_sep.layer_name
        peak_auroc = best_sep.auroc
        peak_cd = best_sep.cohens_d
        peak_p = best_sep.permutation_p
    else:
        peak_sep_layer = None
        peak_auroc = None
        peak_cd = None
        peak_p = None

    best_comm = max(
        layer_stats,
        key=lambda st: float(
            st.reasoning_mean_norm if st.reasoning_mean_norm is not None else st.mean_commutator_norm
        ),
    )
    best_eff = max(layer_stats, key=lambda st: st.effective_rank)

    id_max_overall = (
        max(
            (st.identity_max_norm for st in layer_stats if st.identity_max_norm is not None),
            default=None,
        )
        if id_prs
        else None
    )

    def _flip_rate(group: Sequence[PairCommutatorResult]) -> Optional[float]:
        flips = [1.0 if pr.top1_flipped else 0.0 for pr in group if pr.top1_flipped is not None]
        return float(np.mean(flips)) if flips else None

    def _mean_kl(group: Sequence[PairCommutatorResult]) -> Optional[float]:
        kls = [float(pr.logit_sym_kl) for pr in group if pr.logit_sym_kl is not None]
        return float(np.mean(kls)) if kls else None

    r_lens = [0.5 * (pr.token_len_ab + pr.token_len_ba) for pr in reasoning_prs]
    c_lens = [0.5 * (pr.token_len_ab + pr.token_len_ba) for pr in comm_prs]
    max_len_diff = max((pr.length_diff for pr in pair_results), default=0)

    return CommutatorProfile(
        model_name=str(m_name),
        layer_names=captured_layers,
        layers=layer_stats,
        pairs=pair_results,
        peak_separation_layer=peak_sep_layer,
        peak_commutator_layer=best_comm.layer_name,
        peak_effective_rank_layer=best_eff.layer_name,
        peak_auroc=peak_auroc,
        peak_cohens_d=peak_cd,
        peak_permutation_p=peak_p,
        max_effective_rank=best_eff.effective_rank,
        identity_max_commutator_norm=id_max_overall,
        reasoning_top1_flip_rate=_flip_rate(reasoning_prs),
        commutative_top1_flip_rate=_flip_rate(comm_prs),
        identity_top1_flip_rate=_flip_rate(id_prs),
        reasoning_mean_logit_sym_kl=_mean_kl(reasoning_prs),
        commutative_mean_logit_sym_kl=_mean_kl(comm_prs),
        mean_token_len_reasoning=float(np.mean(r_lens)) if r_lens else None,
        mean_token_len_commutative=float(np.mean(c_lens)) if c_lens else None,
        max_within_pair_length_diff=int(max_len_diff),
    )


def score_probe_commutativity(
    model: nn.Module,
    tokenizer: Any,
    pairs: Sequence[CommutatorPair],
    *,
    target_layers: Optional[Sequence[str]] = None,
    device: Optional[Union[str, torch.device]] = None,
    sort_descending: bool = True,
) -> List[ProbeCommutativityScore]:
    """Score candidate probes by Lie-bracket commutator sensitivity across ``target_layers``.

    Designed for active probe curation: high-priority scores surface non-commutative multi-step
    reasoning probes automatically above order-insensitive surface trivia.
    """
    profile = compute_commutator_profile(
        model,
        tokenizer,
        pairs,
        layers=target_layers,
        device=device,
        n_permutations=100,
    )
    used_layers = list(profile.layer_names)

    scored: List[ProbeCommutativityScore] = []
    for idx, pr in enumerate(profile.pairs):
        norms = [pr.commutator_norms[ln] for ln in used_layers if ln in pr.commutator_norms]
        angles = [pr.angles_rad[ln] for ln in used_layers if ln in pr.angles_rad]
        snorms = [
            pr.suffix_commutator_norms[ln]
            for ln in used_layers
            if ln in pr.suffix_commutator_norms
        ]
        mean_n = float(np.mean(norms)) if norms else 0.0
        max_n = float(np.max(norms)) if norms else 0.0
        mean_a = float(np.mean(angles)) if angles else 0.0
        mean_sn = float(np.mean(snorms)) if snorms else 0.0
        scored.append(
            ProbeCommutativityScore(
                index=idx,
                rank=0,
                name=pr.name,
                label=pr.label,
                domain=pr.domain,
                is_identity=pr.is_identity,
                priority_score=mean_n,
                mean_commutator_norm=mean_n,
                max_commutator_norm=max_n,
                mean_angle_rad=mean_a,
                mean_suffix_commutator_norm=mean_sn,
                logit_sym_kl=pr.logit_sym_kl,
                top1_flipped=pr.top1_flipped,
                target_layers=used_layers,
            )
        )

    order = sorted(
        range(len(scored)),
        key=lambda i: (scored[i].priority_score, scored[i].max_commutator_norm, -scored[i].index),
        reverse=True,
    )
    for rank_idx, item_idx in enumerate(order, start=1):
        scored[item_idx].rank = rank_idx

    if sort_descending:
        return [scored[i] for i in order]
    return scored


__all__ = [
    "CommutatorPair",
    "CommutatorProfile",
    "LayerCommutatorStats",
    "PairCommutatorResult",
    "ProbeCommutativityScore",
    "compute_auroc",
    "compute_cohens_d",
    "compute_commutator_profile",
    "compute_permutation_pvalue",
    "effective_commutator_rank",
    "make_builtin_commutator_suite",
    "normalized_commutator_metrics",
    "score_probe_commutativity",
]

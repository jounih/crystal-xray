"""Hippocampal abstraction geometry metrics (CCGP, Parallelism Score, Shattering Dimensionality).

Implements the exact geometric observables popularized by Bernardi et al. (Cell 2020)
and Courellis, Minxha, ..., Fusi & Rutishauser (Nature 632, 841-849, 2024) for
distinguishing:
  - Memorization / non-learners (high SD, chance CCGP, ~0 Parallelism Score),
  - Over-collapsed linear subspaces (high CCGP & PS, low SD on nonlinear dichotomies),
  - Curved abstract inference manifolds (simultaneously high CCGP, high PS, and high SD).

Pure NumPy implementation (zero scikit-learn dependency, deterministic closed-form
L2-regularized linear classifiers with primal/dual switching for speed).
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _fit_ridge_binary(
    X_train: np.ndarray,
    y_train: np.ndarray,
    lam: float = 1e-2,
) -> Tuple[np.ndarray, float]:
    """Closed-form L2-regularized binary linear classifier for targets in {-1, +1}."""
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    n, d = X.shape
    mu = X.mean(axis=0)
    Xc = X - mu
    yc = y - y.mean()
    reg = float(lam) * float(max(n, 1))
    if d <= n:
        A = Xc.T @ Xc + reg * np.eye(d, dtype=np.float64)
        w = np.linalg.solve(A, Xc.T @ yc)
    else:
        K = Xc @ Xc.T + reg * np.eye(n, dtype=np.float64)
        alpha = np.linalg.solve(K, yc)
        w = Xc.T @ alpha
    b = float(y.mean() - mu @ w)
    return w, b


def _predict_binary(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    scores = np.asarray(X, dtype=np.float64) @ w + b
    return np.where(scores >= 0.0, 1.0, -1.0)


def compute_parallelism_score(
    centroids: np.ndarray,
    factor_bits: np.ndarray,
    factor_idx: int,
) -> float:
    """Mean pairwise cosine similarity of parallel difference vectors along one binary factor.

    Given condition centroids indexed by binary factor coordinates in ``factor_bits``
    (shape ``[n_conds, n_factors]``), pairs conditions that differ ONLY on ``factor_idx``,
    normalizes each displacement vector, and returns the mean pairwise cosine across
    all parallel edges. Values near ``+1.0`` indicate parallel disentangled planes;
    values near ``0.0`` indicate scrambled / memorized condition islands.
    """
    bits = np.asarray(factor_bits, dtype=np.int64)
    c_arr = np.asarray(centroids, dtype=np.float64)
    other_cols = [j for j in range(bits.shape[1]) if j != factor_idx]
    pairs_by_other: Dict[Tuple[int, ...], Dict[int, np.ndarray]] = {}
    for cid in range(len(c_arr)):
        key = tuple(int(bits[cid, j]) for j in other_cols)
        val = int(bits[cid, factor_idx])
        pairs_by_other.setdefault(key, {})[val] = c_arr[cid]

    diffs: List[np.ndarray] = []
    for key in sorted(pairs_by_other):
        dmap = pairs_by_other[key]
        if 0 in dmap and 1 in dmap:
            vec = dmap[1] - dmap[0]
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                diffs.append(vec / norm)
    if len(diffs) < 2:
        return 0.0
    cos_vals = [
        float(np.dot(diffs[i], diffs[j]))
        for i in range(len(diffs))
        for j in range(i + 1, len(diffs))
    ]
    return float(np.mean(cos_vals))


def compute_ccgp(
    X: np.ndarray,
    cond_ids: np.ndarray,
    factor_bits: np.ndarray,
    factor_idx: int,
    lam: float = 1e-2,
    max_splits: int = 64,
) -> float:
    """Cross-Condition Generalization Performance (CCGP) for a single binary factor.

    Trains a linear decoder on half of the complementary sub-conditions and evaluates
    zero-shot generalization on the completely held-out sub-conditions, averaged over
    balanced splits (all 6 splits on a 2x2x2 cube).
    """
    X_arr = np.asarray(X, dtype=np.float64)
    cids = np.asarray(cond_ids, dtype=np.int64)
    bits = np.asarray(factor_bits, dtype=np.int64)

    other_cols = [j for j in range(bits.shape[1]) if j != factor_idx]
    groups: Dict[Tuple[int, ...], Tuple[int, int]] = {}
    for cid in range(len(bits)):
        key = tuple(int(bits[cid, j]) for j in other_cols)
        val = int(bits[cid, factor_idx])
        cur = groups.get(key, (-1, -1))
        groups[key] = (cid, cur[1]) if val == 0 else (cur[0], cid)

    valid_keys = sorted(k for k, (c0, c1) in groups.items() if c0 >= 0 and c1 >= 0)
    k_half = len(valid_keys) // 2
    if k_half == 0:
        return 0.5

    splits = list(itertools.combinations(valid_keys, k_half))
    if len(splits) > max_splits:
        step = max(1, len(splits) // max_splits)
        splits = splits[::step][:max_splits]

    accs: List[float] = []
    for train_keys in splits:
        train_set = set(train_keys)
        test_keys = [k for k in valid_keys if k not in train_set]
        tr_cids = [c for k in train_keys for c in groups[k]]
        te_cids = [c for k in test_keys for c in groups[k]]
        tr_mask = np.isin(cids, tr_cids)
        te_mask = np.isin(cids, te_cids)
        if not np.any(tr_mask) or not np.any(te_mask):
            continue
        y_tr = np.where(bits[cids[tr_mask], factor_idx] == 1, 1.0, -1.0)
        y_te = np.where(bits[cids[te_mask], factor_idx] == 1, 1.0, -1.0)
        w, b = _fit_ridge_binary(X_arr[tr_mask], y_tr, lam=lam)
        preds = _predict_binary(X_arr[te_mask], w, b)
        accs.append(float(np.mean(preds == y_te)))
    return float(np.mean(accs)) if accs else 0.5


def compute_shattering_dimensionality(
    X: np.ndarray,
    cond_ids: np.ndarray,
    n_conds: Optional[int] = None,
    n_folds: int = 4,
    lam: float = 1e-2,
    max_dichotomies: int = 128,
) -> Tuple[float, float, int]:
    """Shattering Dimensionality (SD) across balanced binary dichotomies of conditions.

    For 8 conditions, evaluates all C(8, 4)/2 = 35 balanced dichotomies via stratified
    k-fold linear decoding. Returns ``(mean_sd, min_dichotomy_acc, n_dichotomies)``.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    cids = np.asarray(cond_ids, dtype=np.int64)
    m = int(n_conds) if n_conds is not None else int(cids.max()) + 1
    if m < 2 or m % 2 != 0:
        raise ValueError(f"n_conds must be an even integer >= 2, got {m}")

    half = m // 2
    dichotomies = list(itertools.combinations(range(1, m), half))
    if len(dichotomies) > max_dichotomies:
        step = max(1, len(dichotomies) // max_dichotomies)
        dichotomies = dichotomies[::step][:max_dichotomies]

    fold_of = np.zeros(len(cids), dtype=np.int64)
    for c in range(m):
        idx = np.where(cids == c)[0]
        if len(idx) < n_folds:
            raise ValueError(f"Condition {c} has only {len(idx)} samples (< n_folds={n_folds})")
        fold_of[idx] = np.arange(len(idx)) % n_folds

    dich_accs: List[float] = []
    for pos_tuple in dichotomies:
        pos_mask_c = np.zeros(m, dtype=bool)
        pos_mask_c[list(pos_tuple)] = True
        y_all = np.where(pos_mask_c[cids], 1.0, -1.0)

        fold_scores: List[float] = []
        for f in range(n_folds):
            te = fold_of == f
            tr = ~te
            w, b = _fit_ridge_binary(X_arr[tr], y_all[tr], lam=lam)
            preds = _predict_binary(X_arr[te], w, b)
            fold_scores.append(float(np.mean(preds == y_all[te])))
        dich_accs.append(float(np.mean(fold_scores)))

    return float(np.mean(dich_accs)), float(np.min(dich_accs)), len(dichotomies)


@dataclass
class AbstractionGeometryResult:
    """Courellis-Fusi-Rutishauser representational abstraction profile for one layer."""

    ccgp_by_factor: Dict[str, float]
    ps_by_factor: Dict[str, float]
    mean_ccgp: float
    mean_ps: float
    shattering_dimensionality: float
    min_dichotomy_acc: float
    n_dichotomies: int
    hippocampal_index: float
    regime: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _classify_regime(mean_ccgp: float, sd: float) -> str:
    if mean_ccgp >= 0.70 and sd >= 0.85:
        return "curved_abstract_inference"
    if mean_ccgp >= 0.70 and sd < 0.85:
        return "over_collapsed_linear"
    if mean_ccgp < 0.70 and sd >= 0.85:
        return "memorizer_high_dim"
    return "unstructured_low_sep"


def analyze_abstraction_geometry(
    X: np.ndarray,
    cond_ids: np.ndarray,
    factor_bits: np.ndarray,
    factor_names: Optional[Sequence[str]] = None,
    lam: float = 1e-2,
    n_folds: int = 4,
) -> AbstractionGeometryResult:
    """Audit whether a layer encodes disentangled abstract variables (CCGP & PS)
    while retaining nonlinear readout flexibility (Shattering Dimensionality).

    Args:
        X: Activation matrix of shape ``[N, D]``.
        cond_ids: Integer condition index in ``[0, M-1]`` for each row of ``X``.
        factor_bits: Binary factor coordinate table of shape ``[M, K]`` with entries in ``{0, 1}``.
        factor_names: Optional names for the ``K`` factors.
        lam: L2 ridge regularization weight.
        n_folds: Cross-validation folds for shattering dimensionality.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    cids = np.asarray(cond_ids, dtype=np.int64)
    bits = np.asarray(factor_bits, dtype=np.int64)
    n_conds, n_factors = bits.shape
    names = list(factor_names) if factor_names is not None else [f"factor_{i}" for i in range(n_factors)]
    if len(names) != n_factors:
        raise ValueError(f"Expected {n_factors} factor_names, got {len(names)}")

    centroids = np.stack([X_arr[cids == c].mean(axis=0) for c in range(n_conds)], axis=0)

    ccgp_map: Dict[str, float] = {}
    ps_map: Dict[str, float] = {}
    for f_idx, name in enumerate(names):
        ccgp_map[name] = round(compute_ccgp(X_arr, cids, bits, f_idx, lam=lam), 4)
        ps_map[name] = round(compute_parallelism_score(centroids, bits, f_idx), 4)

    mean_ccgp = float(np.mean(list(ccgp_map.values())))
    mean_ps = float(np.mean(list(ps_map.values())))
    sd_mean, sd_min, n_dich = compute_shattering_dimensionality(
        X_arr, cids, n_conds=n_conds, n_folds=n_folds, lam=lam
    )
    hippo_idx = float(4.0 * max(0.0, mean_ccgp - 0.5) * max(0.0, sd_mean - 0.5))

    return AbstractionGeometryResult(
        ccgp_by_factor=ccgp_map,
        ps_by_factor=ps_map,
        mean_ccgp=round(mean_ccgp, 4),
        mean_ps=round(mean_ps, 4),
        shattering_dimensionality=round(sd_mean, 4),
        min_dichotomy_acc=round(sd_min, 4),
        n_dichotomies=n_dich,
        hippocampal_index=round(hippo_idx, 4),
        regime=_classify_regime(mean_ccgp, sd_mean),
    )


def scan_layer_abstraction(
    activations_by_layer: Dict[str, np.ndarray],
    cond_ids: np.ndarray,
    factor_bits: np.ndarray,
    factor_names: Optional[Sequence[str]] = None,
    lam: float = 1e-2,
) -> Dict[str, Any]:
    """Scan all layers to locate the network's 'hippocampal' abstraction peak
    (highest joint CCGP x Shattering Dimensionality layer)."""
    per_layer: Dict[str, AbstractionGeometryResult] = {}
    for layer_name, X in activations_by_layer.items():
        per_layer[layer_name] = analyze_abstraction_geometry(
            X, cond_ids, factor_bits, factor_names=factor_names, lam=lam
        )
    peak_layer = max(per_layer, key=lambda k: per_layer[k].hippocampal_index) if per_layer else None
    return {
        "peak_abstraction_layer": peak_layer,
        "peak_hippocampal_index": per_layer[peak_layer].hippocampal_index if peak_layer else 0.0,
        "layers": {k: v.to_dict() for k, v in per_layer.items()},
    }

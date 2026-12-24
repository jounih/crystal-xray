"""Black-box omission commutativity, directional causal order & parallel-layer tomography.

Generalizes the non-commuting omission-replay identity

    P_{S} P^{-1} = d_{i_1} d_{i_2} ... d_{i_k}   (for i_1 < i_2 < ... < i_k)

to arbitrary vector-valued black-box stacks (LLMs, Vision Transformers, residual networks,
or combinatorial perturbation / knockout endpoints such as Perturb-seq).

Given ONLY endpoint matrices H_0 (baseline), H_i (omitting component i), and H_{ij}
(omitting components i and j) across N samples/tokens/states:
  1. Computes the 2nd-order omission interaction defect:
         Gamma_{ij} = ||H_{ij} - H_i - H_j + H_0||_F / ||H_0 - mean(H_0)||_F
     which vanishes when components i and j commute on the endpoint manifold.
  2. Fits top-r empirical linear transition operators M_S (Y_S ≈ M_S Y_0) and measures
     both the operator commutator ||M_j M_i - M_i M_j||_F and the directional causal
     asymmetry:
         S(i -> j) = ||M_{ij} - M_i M_j||_F^2 - ||M_{ij} - M_j M_i||_F^2
     where S(i -> j) > 0 indicates component i acts upstream of (before) component j.
  3. Plans globally optimal disjoint parallel layer pairs via exact O(L * K) dynamic
     programming to minimize total interaction cost when reducing sequential depth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class PairTomographyStats:
    """Pairwise black-box omission diagnostics for components (i, j)."""

    i: int
    j: int
    omission_interaction: float
    op_commutator: float
    order_asymmetry: float
    predicted_i_before_j: bool
    single_skip_sum: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "i": self.i,
            "j": self.j,
            "omission_interaction": self.omission_interaction,
            "op_commutator": self.op_commutator,
            "order_asymmetry": self.order_asymmetry,
            "predicted_i_before_j": self.predicted_i_before_j,
            "single_skip_sum": self.single_skip_sum,
        }


@dataclass
class OmissionTomographyResult:
    """Complete black-box omission commutativity and causal-order audit."""

    n_components: int
    pca_rank: int
    single_skip_norms: np.ndarray
    interaction_matrix: np.ndarray
    commutator_matrix: np.ndarray
    order_score_matrix: np.ndarray
    recovered_order: List[int]
    pair_stats: List[PairTomographyStats] = field(default_factory=list)

    def adjacent_interactions(self) -> List[float]:
        """Return omission interaction for consecutive pairs (0,1), (1,2), ..., (L-2,L-1)."""
        return [float(self.interaction_matrix[i, i + 1]) for i in range(self.n_components - 1)]

    def adjacent_single_skip_sums(self) -> List[float]:
        """Return baseline single-layer skip norm sum for consecutive pairs."""
        return [
            float(self.single_skip_norms[i] + self.single_skip_norms[i + 1])
            for i in range(self.n_components - 1)
        ]

    def plan_parallel_pairs(self, k_pairs: int, metric: str = "interaction") -> Tuple[List[int], float]:
        """Find k disjoint adjacent pairs (ell, ell+1) with globally minimum total cost."""
        if metric == "interaction":
            costs = self.adjacent_interactions()
        elif metric == "commutator":
            costs = [float(self.commutator_matrix[i, i + 1]) for i in range(self.n_components - 1)]
        elif metric == "single_skip":
            costs = self.adjacent_single_skip_sums()
        else:
            raise ValueError(f"Unknown metric={metric!r}; expected 'interaction', 'commutator', or 'single_skip'.")
        return plan_parallel_layer_pairs(costs, k_pairs=k_pairs)


def plan_parallel_layer_pairs(adjacent_costs: Sequence[float], k_pairs: int) -> Tuple[List[int], float]:
    """Exact O(L * K) dynamic program selecting k_pairs disjoint adjacent pairs (ell, ell+1)
    minimizing sum of costs. Returns (sorted list of pair start indices ell, total_cost).
    """
    m = len(adjacent_costs)  # number of adjacent pairs = L - 1
    if k_pairs <= 0:
        return [], 0.0
    max_possible = (m + 1) // 2
    if k_pairs > max_possible:
        raise ValueError(f"Cannot pick {k_pairs} disjoint adjacent pairs out of {m + 1} layers (max {max_possible}).")

    inf = float("inf")
    # dp[idx][c] = min cost choosing c disjoint pairs from indices [0 .. idx-1]
    dp = [[inf] * (k_pairs + 1) for _ in range(m + 1)]
    take = [[False] * (k_pairs + 1) for _ in range(m + 1)]
    for idx in range(m + 1):
        dp[idx][0] = 0.0

    for idx in range(1, m + 1):
        pair_i = idx - 1
        cost_i = float(adjacent_costs[pair_i])
        prev_disjoint = max(0, idx - 2)
        for c in range(1, k_pairs + 1):
            skip_cost = dp[idx - 1][c]
            use_cost = dp[prev_disjoint][c - 1] + cost_i
            if use_cost < skip_cost:
                dp[idx][c] = use_cost
                take[idx][c] = True
            else:
                dp[idx][c] = skip_cost
                take[idx][c] = False

    chosen: List[int] = []
    idx, c = m, k_pairs
    while c > 0 and idx > 0:
        if take[idx][c]:
            chosen.append(idx - 1)
            idx = max(0, idx - 2)
            c -= 1
        else:
            idx -= 1
    chosen.reverse()
    return chosen, float(dp[m][k_pairs])


def audit_omission_commutativity(
    H0: np.ndarray,
    H_single: Sequence[np.ndarray],
    H_pairs: Dict[Tuple[int, int], np.ndarray],
    *,
    rank_r: int = 32,
    ridge: float = 1e-2,
) -> OmissionTomographyResult:
    """Audit pairwise commutativity and directional causal order purely from endpoint matrices.

    Parameters
    ----------
    H0:
        Baseline endpoint matrix of shape ``(N, D)`` (e.g., N tokens or cell states x D features).
    H_single:
        Sequence of length ``L``, where ``H_single[i]`` has shape ``(N, D)`` when omitting component ``i``.
    H_pairs:
        Mapping ``(i, j) -> H_{ij}`` (with ``i < j``) of shape ``(N, D)`` when omitting both ``i`` and ``j``.
        May contain all ``L*(L-1)/2`` pairs (for global causal order recovery) or only adjacent pairs
        ``(ell, ell+1)`` (for fast O(L) parallelization planning).
    rank_r:
        Dimension of top PCA subspace used to fit empirical transition operators ``M_S``.
    ridge:
        Relative ridge regularization scaled by mean eigenvalue of ``Z_0^T Z_0``.
    """
    H0_arr = np.asarray(H0, dtype=np.float64)
    if H0_arr.ndim != 2:
        raise ValueError(f"Expected 2D H0 of shape (N, D), got {H0_arr.shape}.")
    if not np.isfinite(H0_arr).all():
        raise ValueError("H0 contains NaN or Inf values (check model dtype; prefer float32/bfloat16).")
    n_comp = len(H_single)
    if n_comp < 2:
        raise ValueError("Need at least 2 components for pairwise omission tomography.")

    mu = H0_arr.mean(axis=0, keepdims=True)
    H0c = H0_arr - mu
    h0_norm = float(np.linalg.norm(H0c, ord="fro")) + 1e-12

    _, _, Vt = np.linalg.svd(H0c, full_matrices=False)
    r = min(int(rank_r), Vt.shape[0], H0_arr.shape[0] - 1 if H0_arr.shape[0] > 1 else 1)
    r = max(1, r)
    U = Vt[:r].T  # (D, r)
    Z0 = H0c @ U  # (N, r)

    gram = Z0.T @ Z0
    lam = float(ridge) * max(1e-12, float(np.trace(gram)) / r)
    gram_inv = np.linalg.inv(gram + lam * np.eye(r, dtype=np.float64))

    def fit_operator(H_s: np.ndarray) -> np.ndarray:
        H_s_arr = np.asarray(H_s, dtype=np.float64)
        Z_s = (H_s_arr - H_s_arr.mean(axis=0, keepdims=True)) @ U
        return (Z_s.T @ Z0) @ gram_inv

    H_s_arr = [np.asarray(h, dtype=np.float64) for h in H_single]
    M_single = [fit_operator(h) for h in H_s_arr]
    single_norms = np.array(
        [float(np.linalg.norm(h - H0_arr, ord="fro")) / h0_norm for h in H_s_arr], dtype=np.float64
    )

    inter_mat = np.zeros((n_comp, n_comp), dtype=np.float64)
    comm_mat = np.zeros((n_comp, n_comp), dtype=np.float64)
    score_mat = np.zeros((n_comp, n_comp), dtype=np.float64)
    pair_stats: List[PairTomographyStats] = []

    for (raw_i, raw_j), H_ij_raw in H_pairs.items():
        i, j = (raw_i, raw_j) if raw_i < raw_j else (raw_j, raw_i)
        H_ij = np.asarray(H_ij_raw, dtype=np.float64)
        M_ij = fit_operator(H_ij)

        # Right-acting convention: if i precedes j, M_{ij} ≈ M_j @ M_i
        err_i_before_j = float(np.linalg.norm(M_ij - M_single[j] @ M_single[i], ord="fro"))
        err_j_before_i = float(np.linalg.norm(M_ij - M_single[i] @ M_single[j], ord="fro"))
        asym = err_j_before_i ** 2 - err_i_before_j ** 2
        c_norm = float(np.linalg.norm(M_single[j] @ M_single[i] - M_single[i] @ M_single[j], ord="fro"))
        inter = float(np.linalg.norm(H_ij - H_s_arr[i] - H_s_arr[j] + H0_arr, ord="fro")) / h0_norm

        inter_mat[i, j] = inter_mat[j, i] = inter
        comm_mat[i, j] = comm_mat[j, i] = c_norm
        score_mat[i, j] = asym
        score_mat[j, i] = -asym

        pair_stats.append(
            PairTomographyStats(
                i=i,
                j=j,
                omission_interaction=inter,
                op_commutator=c_norm,
                order_asymmetry=asym,
                predicted_i_before_j=bool(asym > 0.0),
                single_skip_sum=float(single_norms[i] + single_norms[j]),
            )
        )

    # Copeland tournament ranking with soft margin tie-breaker
    wins = np.sum(score_mat > 0.0, axis=1)
    nonzero_abs = np.abs(score_mat[score_mat != 0.0])
    scale = float(np.median(nonzero_abs)) if nonzero_abs.size else 1.0
    tie_score = np.sum(np.tanh(score_mat / max(1e-12, scale)), axis=1)
    recovered_order = sorted(range(n_comp), key=lambda idx: (-int(wins[idx]), -float(tie_score[idx]), idx))

    return OmissionTomographyResult(
        n_components=n_comp,
        pca_rank=r,
        single_skip_norms=single_norms,
        interaction_matrix=inter_mat,
        commutator_matrix=comm_mat,
        order_score_matrix=score_mat,
        recovered_order=recovered_order,
        pair_stats=pair_stats,
    )


def scan_module_list_omission(
    forward_fn: Callable[[], Any],
    layers: Sequence[Any],
    *,
    pairs: Optional[Iterable[Tuple[int, int]]] = None,
    adjacent_only: bool = True,
    rank_r: int = 32,
    ridge: float = 1e-2,
) -> OmissionTomographyResult:
    """Run black-box omission tomography on any PyTorch ``nn.ModuleList`` of residual blocks.

    ``forward_fn()`` should execute a no-grad forward pass and return a 2D numpy array (or
    torch.Tensor) of final representations of shape ``(N, D)``.
    When ``adjacent_only=True`` (default), runs in just ``2L`` forward passes (fast O(L) scan
    for parallel-layer planning!). Set ``adjacent_only=False`` for all ``L*(L-1)/2`` pairs.
    """
    n_layers = len(layers)
    if pairs is None:
        if adjacent_only:
            pair_list = [(i, i + 1) for i in range(n_layers - 1)]
        else:
            pair_list = [(i, j) for i in range(n_layers) for j in range(i + 1, n_layers)]
    else:
        pair_list = [(min(i, j), max(i, j)) for i, j in pairs]

    def _to_np(x: Any) -> np.ndarray:
        if hasattr(x, "detach"):
            x = x.detach().float().cpu().numpy()
        return np.asarray(x, dtype=np.float64)

    def _run_omit(omit: Tuple[int, ...]) -> np.ndarray:
        handles = []

        def _make_skip():
            def _hook(_mod, args, _kwargs, out):
                # Preserve tuple return convention if the layer returns (hidden_states, ...)
                if isinstance(out, tuple):
                    return (args[0],) + out[1:]
                return args[0]

            return _hook

        for idx in omit:
            handles.append(layers[idx].register_forward_hook(_make_skip(), with_kwargs=True))
        try:
            return _to_np(forward_fn())
        finally:
            for hd in handles:
                hd.remove()

    H0 = _run_omit(())
    H_single = [_run_omit((i,)) for i in range(n_layers)]
    H_pairs = {pair: _run_omit(pair) for pair in pair_list}
    return audit_omission_commutativity(H0, H_single, H_pairs, rank_r=rank_r, ridge=ridge)


@dataclass(frozen=True)
class HigherOrderSynergyReport:
    """Exact Mobius body-order conservation and >=3-body synergy audit from <=2-way omissions.

    Generalizes the private-clock vulnerability conservation identity ``sum_i d_i = k * Delta``
    to arbitrary scalar or vector-valued black-box endpoints ``H(S)`` on ``{0, 1}^N``.

    For any subset-omission function with multilinear Mobius expansion
    ``H(1) - H(0) = sum_i c_i + sum_{i<j} c_{ij} + sum_{|S|>=3} c_S``, let:
      - ``Delta_tot = H_0 - H_all`` (total signal carried by all ``N`` components)
      - ``delta_i = H_0 - H_i`` (single-component omission drop)
      - ``B_{ij} = H_{ij} - H_i - H_j + H_0`` (2nd-order signed Mobius bond)

    Then the exact ``>=3``-body Mobius residual
        ``R_ge3 = Delta_tot - sum_i delta_i + sum_{i<j} B_{ij} = sum_{|S|>=3} C(|S|-1, 2) * c_S``
    vanishes IDENTICALLY for every 1-body and 2-body network (both cooperative AND and
    redundant Hydra OR circuits) and detects genuine ``>=3``-body synergy with ZERO 3-way passes.
    """

    n_components: int
    total_signal_norm: float
    effective_body_order: float          # <sum_i delta_i, Delta_tot> / ||Delta_tot||^2 (1=add, 2=AND, 0=OR, 3=3-body)
    single_contributions: np.ndarray     # shape (N,): <delta_i, Delta_tot> / ||Delta_tot||^2 (sums to k_eff)
    signed_bond_matrix: np.ndarray       # shape (N, N): <B_{ij}, Delta_tot> / ||Delta_tot||^2 (+ = AND, - = Hydra OR)
    bond_norm_matrix: np.ndarray         # shape (N, N): ||B_{ij}||_F / ||Delta_tot||_F
    higher_order_residual_ratio: float   # ||R_ge3||_F / ||Delta_tot||_F (0 for all <=2-body, >0 for >=3-body)
    higher_order_projected: float        # <R_ge3, Delta_tot> / ||Delta_tot||^2
    has_higher_order_synergy: bool       # True when higher_order_residual_ratio > synergy_tol
    cooperative_pair_count: int          # Pairs with signed_bond > bond_tol (AND-like synergy)
    redundant_pair_count: int            # Pairs with signed_bond < -bond_tol (Hydra backup / OR-like)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_components": int(self.n_components),
            "total_signal_norm": float(self.total_signal_norm),
            "effective_body_order": float(self.effective_body_order),
            "single_contributions": [float(x) for x in self.single_contributions],
            "higher_order_residual_ratio": float(self.higher_order_residual_ratio),
            "higher_order_projected": float(self.higher_order_projected),
            "has_higher_order_synergy": bool(self.has_higher_order_synergy),
            "cooperative_pair_count": int(self.cooperative_pair_count),
            "redundant_pair_count": int(self.redundant_pair_count),
        }


def audit_higher_order_synergy(
    H0: Any,
    H_all: Any,
    H_single: Sequence[Any],
    H_pairs: Dict[Tuple[int, int], Any],
    *,
    synergy_tol: float = 1e-6,
    bond_tol: float = 1e-6,
    eps: float = 1e-12,
) -> HigherOrderSynergyReport:
    """Detect >=3-body synergy and separate cooperative AND vs Hydra backup using ONLY <=2-way omissions.

    Parameters
    ----------
    H0:
        Baseline endpoint (scalar float or arbitrary NumPy array) with all ``N`` components active.
    H_all:
        Endpoint with all ``N`` components omitted simultaneously.
    H_single:
        Sequence of length ``N``, where ``H_single[i]`` omits component ``i``.
    H_pairs:
        Complete mapping ``(i, j) -> H_{ij}`` for all ``N * (N - 1) / 2`` pairs ``0 <= i < j < N``.
    synergy_tol:
        Threshold on ``||R_ge3||_F / ||Delta_tot||_F`` to flag genuine ``>=3``-body synergy.
    bond_tol:
        Threshold on normalized signed bond entries to count cooperative (+) vs redundant (-) pairs.
    """
    h0 = np.asarray(H0, dtype=np.float64)
    h_all = np.asarray(H_all, dtype=np.float64)
    if h_all.shape != h0.shape:
        raise ValueError(f"H_all shape {h_all.shape} does not match H0 shape {h0.shape}.")
    n_comp = len(H_single)
    if n_comp < 2:
        raise ValueError("Need at least 2 components for higher-order synergy tomography.")

    singles = [np.asarray(h, dtype=np.float64) for h in H_single]
    for idx, hs in enumerate(singles):
        if hs.shape != h0.shape:
            raise ValueError(f"H_single[{idx}] shape {hs.shape} does not match H0 shape {h0.shape}.")

    expected_pairs = n_comp * (n_comp - 1) // 2
    norm_pairs: Dict[Tuple[int, int], np.ndarray] = {}
    for (raw_i, raw_j), h_raw in H_pairs.items():
        if raw_i == raw_j:
            raise ValueError(f"Invalid diagonal pair ({raw_i}, {raw_j}).")
        i, j = (int(raw_i), int(raw_j)) if raw_i < raw_j else (int(raw_j), int(raw_i))
        if not (0 <= i < j < n_comp):
            raise ValueError(f"Pair ({i}, {j}) out of range for n_components={n_comp}.")
        arr = np.asarray(h_raw, dtype=np.float64)
        if arr.shape != h0.shape:
            raise ValueError(f"H_pairs[({i}, {j})] shape {arr.shape} does not match H0 shape {h0.shape}.")
        norm_pairs[(i, j)] = arr
    if len(norm_pairs) != expected_pairs:
        raise ValueError(
            f"audit_higher_order_synergy requires all {expected_pairs} pairs for exact Mobius closure, "
            f"got {len(norm_pairs)}."
        )

    delta_tot = h0 - h_all
    tot_sq = float(np.sum(delta_tot * delta_tot))
    tot_norm = float(np.sqrt(tot_sq))
    denom_sq = max(tot_sq, float(eps) ** 2)
    denom_norm = max(tot_norm, float(eps))

    deltas = [h0 - hs for hs in singles]
    s1_vec = np.zeros_like(delta_tot, dtype=np.float64)
    single_contrib = np.zeros(n_comp, dtype=np.float64)
    for i, di in enumerate(deltas):
        s1_vec += di
        single_contrib[i] = float(np.sum(di * delta_tot) / denom_sq)

    s2_vec = np.zeros_like(delta_tot, dtype=np.float64)
    signed_bonds = np.zeros((n_comp, n_comp), dtype=np.float64)
    bond_norms = np.zeros((n_comp, n_comp), dtype=np.float64)
    coop_cnt = 0
    red_cnt = 0
    for i in range(n_comp):
        for j in range(i + 1, n_comp):
            b_ij = norm_pairs[(i, j)] - singles[i] - singles[j] + h0
            s2_vec += b_ij
            signed_val = float(np.sum(b_ij * delta_tot) / denom_sq)
            norm_val = float(np.linalg.norm(b_ij) / denom_norm)
            signed_bonds[i, j] = signed_bonds[j, i] = signed_val
            bond_norms[i, j] = bond_norms[j, i] = norm_val
            if signed_val > float(bond_tol):
                coop_cnt += 1
            elif signed_val < -float(bond_tol):
                red_cnt += 1

    r_ge3_vec = delta_tot - s1_vec + s2_vec
    r_ge3_ratio = float(np.linalg.norm(r_ge3_vec) / denom_norm)
    r_ge3_proj = float(np.sum(r_ge3_vec * delta_tot) / denom_sq)
    k_eff = float(np.sum(single_contrib))

    return HigherOrderSynergyReport(
        n_components=n_comp,
        total_signal_norm=tot_norm,
        effective_body_order=k_eff,
        single_contributions=single_contrib,
        signed_bond_matrix=signed_bonds,
        bond_norm_matrix=bond_norms,
        higher_order_residual_ratio=r_ge3_ratio,
        higher_order_projected=r_ge3_proj,
        has_higher_order_synergy=bool(r_ge3_ratio > float(synergy_tol)),
        cooperative_pair_count=coop_cnt,
        redundant_pair_count=red_cnt,
    )

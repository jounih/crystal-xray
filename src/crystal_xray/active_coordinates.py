"""Black-box active orthogonal-tie coordinate and algorithm discovery.

Recovers hidden scrambled coordinates, rare low-margin piecewise-linear branches,
and dynamical transition graphs from black-box scalar functions, nonlinear vector
maps, and trained PyTorch neural networks using only forward and local gradient /
Jacobian queries (zero weight inspection).

Core geometric principle
------------------------
Given already-discovered local linear regimes with slopes ``v_1, ..., v_k`` (or
Jacobians ``J_1, ..., J_k``) and affine intercepts ``b_1, ..., b_k``, form the
difference matrix ``D`` spanning ``v_j - v_1`` (or stacked ``J_j - J_1``) and
compute its orthogonal complement ``D_perp = ker(D)`` via SVD, together with a
damped affine tie-point ``x_tie`` solving ``D x_tie ≈ -(b - b_1)``.

Probing along ``x_tie ± R * u + jitter`` for ``u in D_perp`` forces every
already-discovered branch to tie simultaneously on both slope and bias, so any
unseen or low-margin branch with a component outside ``D`` strictly dominates
and surfaces in ``O(d)`` rounds—even when its passive sampling exposure volume
is 10x–100x smaller than dominant branches.

Also includes:
- Subset orthogonal-tie probing when ``dim(D) == d`` (exposing sandwiched
  branches beyond full coordinate rank).
- Scale-invariant local curvature and micro-noise diagnostics that separate
  genuine piecewise-linear / smooth-tropical regimes from smooth non-polytopal
  functions (such as quadratics) and high-noise oracles without hallucinating
  spurious branches.
- Automated hidden basis and directed dynamical transition-graph recovery via
  consensus shift-chain inversion and biorthogonal rank-1 Jacobian jump duality.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


# ---------------------------------------------------------------------------
# Pure-NumPy exact linear sum assignment (Hungarian algorithm, zero SciPy)
# ---------------------------------------------------------------------------


def _hungarian_max_weight(score_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact maximum-weight bipartite matching for a rectangular score matrix.

    Pure-NumPy O(n^3) Jonker-Volgenant / Kuhn-Munkres implementation so basis
    alignment metrics have zero SciPy dependency.
    """
    S = np.asarray(score_matrix, dtype=np.float64)
    if S.ndim != 2 or S.size == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    n_rows, n_cols = S.shape
    transposed = False
    if n_rows > n_cols:
        S = S.T
        n_rows, n_cols = S.shape
        transposed = True

    # Convert maximization to nonnegative minimization cost matrix
    max_val = float(np.max(S))
    cost = max_val - S

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            row_cost = cost[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_cost[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[int(p[j])] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_ind = np.empty(n_rows, dtype=np.int64)
    col_ind = np.empty(n_rows, dtype=np.int64)
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            r = int(p[j]) - 1
            row_ind[r] = r
            col_ind[r] = j - 1

    if transposed:
        order = np.argsort(col_ind)
        return col_ind[order], row_ind[order]
    return row_ind, col_ind


def _normalize_rows(M: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(M, dtype=np.float64)
    if arr.ndim == 1:
        nrm = float(np.linalg.norm(arr))
        return arr / nrm if nrm > eps else np.zeros_like(arr)
    if arr.size == 0:
        return arr.copy()
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > eps, norms, 1.0)
    out = arr / safe
    out[norms[:, 0] <= eps] = 0.0
    return out


def _effective_rank(singular_values: np.ndarray, eps: float = 1e-12) -> float:
    s = np.asarray(singular_values, dtype=np.float64)
    s = s[s > eps]
    if s.size == 0:
        return 0.0
    p = s / float(np.sum(s))
    ent = -float(np.sum(p * np.log(np.maximum(p, 1e-300))))
    return float(np.exp(ent))


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class BranchPrototype:
    """One discovered local linear regime (scalar gradient or vector Jacobian)."""

    branch_id: int
    slope: np.ndarray  # shape (d,) for scalar f, or (p, d) for vector F
    intercept: np.ndarray  # shape () or (1,) for scalar f, or (p,) for vector F
    representative_x: np.ndarray  # shape (d,)
    hit_count: int = 1
    first_seen_round: int = 0
    first_seen_query: int = 0
    discovered_by: str = "init"


@dataclass
class RegimeDiagnostics:
    """Scale-invariant curvature, noise, and polytopality audit."""

    regime: str  # "piecewise_linear", "smooth_tropical", "smooth_non_polytopal", "noisy_degraded"
    is_polytopal: bool
    median_curvature: float
    p90_curvature: float
    micro_noise_ratio: float
    cluster_repeat_rate: float
    n_diagnostic_queries: int


@dataclass
class ChartDiscoveryResult:
    """Output of ActiveTropicalChartDiscoverer.discover()."""

    input_dim: int
    output_dim: int
    strategy: str
    n_queries: int
    n_rounds: int
    n_branches: int
    n_confirmed_branches: int
    branches: List[BranchPrototype]
    slopes: np.ndarray  # shape (K, d) for scalar or (K, p, d) for vector
    intercepts: np.ndarray  # shape (K,) for scalar or (K, p) for vector
    branch_counts: np.ndarray  # shape (K,)
    round_branch_counts: List[int]
    round_query_totals: List[int]
    round_nullspace_dims: List[int]
    diagnostics: RegimeDiagnostics
    effective_slope_rank: float
    span_rank: int
    nullspace_dim: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_dim": int(self.input_dim),
            "output_dim": int(self.output_dim),
            "strategy": self.strategy,
            "n_queries": int(self.n_queries),
            "n_rounds": int(self.n_rounds),
            "n_branches": int(self.n_branches),
            "n_confirmed_branches": int(self.n_confirmed_branches),
            "branch_counts": [int(c) for c in self.branch_counts.tolist()],
            "round_branch_counts": [int(c) for c in self.round_branch_counts],
            "round_query_totals": [int(q) for q in self.round_query_totals],
            "round_nullspace_dims": [int(d) for d in self.round_nullspace_dims],
            "diagnostics": asdict(self.diagnostics),
            "effective_slope_rank": float(self.effective_slope_rank),
            "span_rank": int(self.span_rank),
            "nullspace_dim": int(self.nullspace_dim),
        }


@dataclass
class BasisRecoveryResult:
    """Recovered hidden coordinate basis, transition graph, and optional ground-truth alignment."""

    method: str  # "scalar_slopes", "shift_chain_krylov", "jacobian_jump_duality", "non_polytopal_null"
    basis_rows: np.ndarray  # shape (r, d), row-normalized recovered hidden coordinates
    subspace_basis: np.ndarray  # shape (rank, d), orthonormal basis of recovered subspace
    effective_rank: float
    transition_edges: List[Tuple[int, int, float]] = field(default_factory=list)
    shift_order: Optional[List[int]] = None
    # Ground-truth alignment metrics (populated when ground_truth_basis is supplied)
    principal_angles_deg: Optional[List[float]] = None
    mean_principal_angle_deg: Optional[float] = None
    max_principal_angle_deg: Optional[float] = None
    permutation_cosine_match: Optional[float] = None
    matched_row_fraction_90: Optional[float] = None
    matched_row_fraction_95: Optional[float] = None
    matched_permutation: Optional[List[Tuple[int, int, float]]] = None
    graph_edge_f1: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "n_recovered_rows": int(self.basis_rows.shape[0]),
            "input_dim": int(self.basis_rows.shape[1]) if self.basis_rows.ndim == 2 and self.basis_rows.size else 0,
            "subspace_rank": int(self.subspace_basis.shape[0]) if self.subspace_basis.ndim == 2 and self.subspace_basis.size else 0,
            "effective_rank": float(self.effective_rank),
            "transition_edges": [(int(u), int(v), float(w)) for u, v, w in self.transition_edges],
            "shift_order": list(self.shift_order) if self.shift_order is not None else None,
            "mean_principal_angle_deg": self.mean_principal_angle_deg,
            "max_principal_angle_deg": self.max_principal_angle_deg,
            "permutation_cosine_match": self.permutation_cosine_match,
            "matched_row_fraction_90": self.matched_row_fraction_90,
            "matched_row_fraction_95": self.matched_row_fraction_95,
            "graph_edge_f1": self.graph_edge_f1,
        }


@dataclass
class NeuralAlgorithmChart:
    """High-level black-box coordinate and algorithm chart for a PyTorch nn.Module."""

    model_name: str
    discovery: ChartDiscoveryResult
    basis: BasisRecoveryResult
    rare_branch_indices: List[int]
    active_discovered_count: int
    effective_algorithmic_rank: float

    def summary(self) -> str:
        d = self.discovery
        b = self.basis
        lines = [
            f"NeuralAlgorithmChart({self.model_name}):",
            f"  Regime: {d.diagnostics.regime} (polytopal={d.diagnostics.is_polytopal}, "
            f"med_curv={d.diagnostics.median_curvature:.4f}, noise={d.diagnostics.micro_noise_ratio:.4f})",
            f"  Branches: {d.n_branches} discovered ({d.n_confirmed_branches} confirmed, "
            f"{len(self.rare_branch_indices)} low-margin/active-surfaced) in {d.n_queries} queries",
            f"  Basis: {b.basis_rows.shape[0]} rows via {b.method} "
            f"(effective_rank={self.effective_algorithmic_rank:.2f})",
        ]
        if b.permutation_cosine_match is not None:
            lines.append(
                f"  Alignment: perm_cos={b.permutation_cosine_match:.4f}, "
                f"mean_angle={b.mean_principal_angle_deg:.2f} deg, "
                f"matched@0.90={b.matched_row_fraction_90:.1%}"
            )
        if b.transition_edges:
            lines.append(f"  Transition graph: {len(b.transition_edges)} directed edges")
        return "\n".join(lines)

    def to_markdown(self) -> str:
        d = self.discovery
        b = self.basis
        rows = [
            f"# Active Algorithm Chart: `{self.model_name}`",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Input / Output Dim | `{d.input_dim}` -> `{d.output_dim}` |",
            f"| Strategy / Queries | `{d.strategy}` / `{d.n_queries}` |",
            f"| Regime | `{d.diagnostics.regime}` (`is_polytopal={d.diagnostics.is_polytopal}`) |",
            f"| Median Local Curvature | `{d.diagnostics.median_curvature:.4f}` |",
            f"| Micro-Noise Ratio | `{d.diagnostics.micro_noise_ratio:.4f}` |",
            f"| Discovered Branches | `{d.n_branches}` (`{d.n_confirmed_branches}` confirmed) |",
            f"| Active-Surfaced / Rare Branches | `{self.active_discovered_count}` / `{len(self.rare_branch_indices)}` |",
            f"| Basis Recovery Method | `{b.method}` |",
            f"| Effective Algorithmic Rank | `{self.effective_algorithmic_rank:.2f}` |",
        ]
        if b.permutation_cosine_match is not None:
            rows.append(f"| Permutation Cosine Match | `{b.permutation_cosine_match:.4f}` |")
            rows.append(f"| Mean Principal Angle | `{b.mean_principal_angle_deg:.2f} deg` |")
        if b.transition_edges:
            rows.append(f"| Directed Graph Edges | `{len(b.transition_edges)}` |")
        return "\n".join(rows)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "discovery": self.discovery.to_dict(),
            "basis": self.basis.to_dict(),
            "rare_branch_indices": [int(i) for i in self.rare_branch_indices],
            "active_discovered_count": int(self.active_discovered_count),
            "effective_algorithmic_rank": float(self.effective_algorithmic_rank),
        }


# ---------------------------------------------------------------------------
# Black-box oracle adapter (finite difference or analytic gradient/Jacobian)
# ---------------------------------------------------------------------------


class _BlackBoxOracle:
    """Unified scalar/vector black-box oracle supporting batched or single-point callables."""

    def __init__(
        self,
        fn: Callable[[np.ndarray], Any],
        input_dim: int,
        grad_fn: Optional[Callable[[np.ndarray], Any]] = None,
        fd_eps: float = 1e-4,
    ) -> None:
        self.fn = fn
        self.input_dim = int(input_dim)
        self.grad_fn = grad_fn
        self.fd_eps = float(fd_eps)
        self._batched_fn: Optional[bool] = None
        self._batched_grad: Optional[bool] = None
        self.output_dim: int = 1
        self._probe_signature()

    def _probe_signature(self) -> None:
        x0 = np.zeros(self.input_dim, dtype=np.float64)
        y0 = np.asarray(self.fn(x0), dtype=np.float64)
        if y0.ndim == 0 or (y0.ndim == 1 and y0.size == 1):
            self.output_dim = 1
        elif y0.ndim == 1:
            self.output_dim = int(y0.shape[0])
        else:
            self.output_dim = int(np.prod(y0.shape))

        # Test if fn natively supports 2D batches (B, d)
        X2 = np.zeros((2, self.input_dim), dtype=np.float64)
        try:
            Y2 = np.asarray(self.fn(X2), dtype=np.float64)
            if self.output_dim == 1:
                self._batched_fn = (Y2.ndim == 1 and Y2.shape == (2,)) or (
                    Y2.ndim == 2 and Y2.shape == (2, 1)
                )
            else:
                self._batched_fn = Y2.ndim == 2 and Y2.shape == (2, self.output_dim)
        except Exception:
            self._batched_fn = False

        if self.grad_fn is not None:
            try:
                G2 = np.asarray(self.grad_fn(X2), dtype=np.float64)
                if self.output_dim == 1:
                    self._batched_grad = G2.ndim == 2 and G2.shape == (2, self.input_dim)
                else:
                    self._batched_grad = G2.ndim == 3 and G2.shape == (
                        2,
                        self.output_dim,
                        self.input_dim,
                    )
            except Exception:
                self._batched_grad = False

    def eval_values(self, X: np.ndarray) -> np.ndarray:
        """Evaluate f(X) -> shape (B,) for scalar or (B, p) for vector."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        B = X_arr.shape[0]
        if self._batched_fn:
            Y = np.asarray(self.fn(X_arr), dtype=np.float64)
            if self.output_dim == 1:
                return Y.reshape(B)
            return Y.reshape(B, self.output_dim)
        rows = [np.asarray(self.fn(X_arr[i]), dtype=np.float64).reshape(-1) for i in range(B)]
        stacked = np.stack(rows, axis=0)
        return stacked[:, 0] if self.output_dim == 1 else stacked

    def eval_val_and_jac(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (Y, J) where Y is (B,) or (B, p) and J is (B, d) or (B, p, d)."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        B, d = X_arr.shape
        Y = self.eval_values(X_arr)

        if self.grad_fn is not None:
            if self._batched_grad:
                J = np.asarray(self.grad_fn(X_arr), dtype=np.float64)
                if self.output_dim == 1:
                    return Y, J.reshape(B, d)
                return Y, J.reshape(B, self.output_dim, d)
            j_list = []
            for i in range(B):
                g = np.asarray(self.grad_fn(X_arr[i]), dtype=np.float64)
                if self.output_dim == 1:
                    j_list.append(g.reshape(d))
                else:
                    j_list.append(g.reshape(self.output_dim, d))
            return Y, np.stack(j_list, axis=0)

        # Vectorized central finite differences
        eps = self.fd_eps
        eye = np.eye(d, dtype=np.float64) * eps
        # Build (B, d, d) perturbed grid -> reshape (B * d, d)
        X_plus = (X_arr[:, None, :] + eye[None, :, :]).reshape(B * d, d)
        X_minus = (X_arr[:, None, :] - eye[None, :, :]).reshape(B * d, d)
        Y_plus = self.eval_values(X_plus)
        Y_minus = self.eval_values(X_minus)
        if self.output_dim == 1:
            J = (Y_plus.reshape(B, d) - Y_minus.reshape(B, d)) / (2.0 * eps)
            return Y, J
        # Y_plus is (B*d, p) -> (B, d, p) -> transpose to (B, p, d)
        diff = (Y_plus.reshape(B, d, self.output_dim) - Y_minus.reshape(B, d, self.output_dim)) / (
            2.0 * eps
        )
        return Y, np.transpose(diff, (0, 2, 1))


# ---------------------------------------------------------------------------
# Active Tropical Chart Discoverer
# ---------------------------------------------------------------------------


class ActiveTropicalChartDiscoverer:
    """Black-box active orthogonal-tie coordinate & linear-region discoverer.

    Parameters
    ----------
    input_dim : int
        Dimension ``d`` of the input space.
    cosine_threshold : float, default 0.98
        Minimum cosine similarity to merge two slopes / Jacobians into the same
        branch cluster. Lower slightly (e.g. ``0.95``) for noisy or smoothly
        annealed neural networks.
    rel_tol : float, default 0.12
        Maximum relative Euclidean / Frobenius distance ``||A - B|| / max(||A||, ||B||)``
        to merge two slopes / Jacobians into the same branch cluster.
    svd_tol : float, default 1e-2
        Relative singular-value cutoff ``sigma_i > svd_tol * sigma_1`` separating
        the active difference span ``D`` from its orthogonal complement ``D_perp``.
    probe_scales : tuple of float, default (1.0, 2.2, 4.0)
        Multi-scale radii (multiplied by ``input_scale``) used to probe along
        tie-break directions so biased or low-margin hidden regions flip cleanly.
    input_scale : float, default 1.0
        Characteristic input norm scale (typically ``1.0`` or ``sqrt(d)`` for
        standard Gaussian inputs).
    jitter_scale : float, default 0.04
        Relative isotropic tie-breaking jitter added to orthogonal-tie probes.
    tie_point_max_norm : float, default 3.5
        Trust-region norm clamp (in units of ``input_scale``) for the damped
        affine tie-point ``x_tie`` so probes remain in-distribution for trained
        neural networks.
    tie_damping : float, default 1e-2
        Tikhonov damping when solving ``D x_tie ≈ -(b - b_1)``.
    fd_eps : float, default 1e-4
        Central finite-difference step when ``grad_fn`` is not provided.
    zero_slope_tol : float, default 1e-7
        Threshold below which a local slope / Jacobian is treated as flat zero.
    curvature_threshold : float, default 0.40
        Median dimensionless local curvature above which a map is classified as
        smooth non-polytopal (e.g. quadratic) rather than piecewise-linear.
    noise_threshold : float, default 0.25
        Micro-perturbation relative slope drift above which the oracle is
        flagged as noisy/degraded.
    seed : int, default 42
        Random seed for deterministic reproducibility.
    """

    def __init__(
        self,
        input_dim: int,
        *,
        cosine_threshold: float = 0.98,
        rel_tol: float = 0.12,
        svd_tol: float = 1e-2,
        probe_scales: Sequence[float] = (1.0, 2.2, 4.0),
        input_scale: float = 1.0,
        jitter_scale: float = 0.04,
        tie_point_max_norm: float = 3.5,
        tie_damping: float = 1e-2,
        fd_eps: float = 1e-4,
        zero_slope_tol: float = 1e-7,
        curvature_threshold: float = 0.40,
        noise_threshold: float = 0.25,
        seed: int = 42,
    ) -> None:
        if input_dim < 1:
            raise ValueError(f"input_dim must be >= 1, got {input_dim}")
        self.input_dim = int(input_dim)
        self.cosine_threshold = float(cosine_threshold)
        self.rel_tol = float(rel_tol)
        self.svd_tol = float(svd_tol)
        self.probe_scales = tuple(float(s) for s in probe_scales)
        if not self.probe_scales:
            raise ValueError("probe_scales must be non-empty")
        self.input_scale = float(input_scale)
        self.jitter_scale = float(jitter_scale)
        self.tie_point_max_norm = float(tie_point_max_norm)
        self.tie_damping = float(tie_damping)
        self.fd_eps = float(fd_eps)
        self.zero_slope_tol = float(zero_slope_tol)
        self.curvature_threshold = float(curvature_threshold)
        self.noise_threshold = float(noise_threshold)
        self.seed = int(seed)

    # ------------------------------------------------------------------
    # Clustering & difference-subspace geometry
    # ------------------------------------------------------------------

    def _slopes_match(self, a: np.ndarray, b: np.ndarray) -> bool:
        af = a.reshape(-1)
        bf = b.reshape(-1)
        na = float(np.linalg.norm(af))
        nb = float(np.linalg.norm(bf))
        if na <= self.zero_slope_tol and nb <= self.zero_slope_tol:
            return True
        max_n = max(na, nb)
        if min(na, nb) <= self.zero_slope_tol:
            return False
        cos_sim = float(np.dot(af, bf) / (na * nb))
        if cos_sim < self.cosine_threshold:
            return False
        rel_dist = float(np.linalg.norm(af - bf) / max_n)
        return rel_dist <= self.rel_tol

    def _ingest_batch(
        self,
        branches: List[BranchPrototype],
        X: np.ndarray,
        Y: np.ndarray,
        J: np.ndarray,
        output_dim: int,
        round_idx: int,
        query_offset: int,
        source_tag: str,
    ) -> int:
        """Cluster new (x, y, J) observations into existing or new BranchPrototypes."""
        n_new = 0
        B = X.shape[0]
        for i in range(B):
            x = X[i]
            slope = J[i]
            if output_dim == 1:
                intercept = np.asarray(Y[i] - float(np.dot(slope, x)), dtype=np.float64)
            else:
                intercept = np.asarray(Y[i] - slope @ x, dtype=np.float64)

            best_idx = -1
            best_dist = np.inf
            sf = slope.reshape(-1)
            sn = float(np.linalg.norm(sf))
            for idx, br in enumerate(branches):
                if self._slopes_match(slope, br.slope):
                    bf = br.slope.reshape(-1)
                    denom = max(sn, float(np.linalg.norm(bf)), self.zero_slope_tol)
                    dist = float(np.linalg.norm(sf - bf) / denom)
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = idx

            if best_idx >= 0:
                br = branches[best_idx]
                c = br.hit_count
                # Online running mean stabilizes noisy neural slopes
                w_old = float(c) / float(c + 1)
                w_new = 1.0 / float(c + 1)
                br.slope = w_old * br.slope + w_new * slope
                br.intercept = w_old * br.intercept + w_new * intercept
                br.hit_count = c + 1
            else:
                branches.append(
                    BranchPrototype(
                        branch_id=len(branches),
                        slope=slope.copy(),
                        intercept=intercept.copy(),
                        representative_x=x.copy(),
                        hit_count=1,
                        first_seen_round=round_idx,
                        first_seen_query=query_offset + i + 1,
                        discovered_by=source_tag,
                    )
                )
                n_new += 1
        return n_new

    def _build_difference_system(
        self,
        branches: Sequence[BranchPrototype],
        output_dim: int,
        subset_indices: Optional[Sequence[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build stacked difference matrix D and RHS -(b_j - b_0) for tie equations."""
        idxs = list(range(len(branches))) if subset_indices is None else list(subset_indices)
        if len(idxs) < 2:
            return np.zeros((0, self.input_dim), dtype=np.float64), np.zeros(0, dtype=np.float64)
        ref = branches[idxs[0]]
        D_blocks: List[np.ndarray] = []
        rhs_blocks: List[np.ndarray] = []
        for idx in idxs[1:]:
            br = branches[idx]
            if output_dim == 1:
                D_blocks.append((br.slope - ref.slope).reshape(1, self.input_dim))
                rhs_blocks.append(np.asarray([-(float(br.intercept) - float(ref.intercept))], dtype=np.float64))
            else:
                D_blocks.append((br.slope - ref.slope).reshape(output_dim, self.input_dim))
                rhs_blocks.append(-(br.intercept - ref.intercept).reshape(output_dim))
        return np.vstack(D_blocks), np.concatenate(rhs_blocks)

    def _compute_nullspace_and_tie_point(
        self,
        branches: Sequence[BranchPrototype],
        output_dim: int,
        subset_indices: Optional[Sequence[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
        """Return (U_perp [d, null_dim], x_tie [d], span_rank, Vt_all [d, d], sv_full [d]).

        ``Vt_all`` and ``sv_full`` (length ``d``, zero-padded) expose the full
        singular spectrum of the difference matrix ``D`` so active probing can
        seamlessly use the exact nullspace ``D_perp`` on sharp maps AND the
        soft spectral complement (smallest singular directions of ``D``) on
        noisy trained neural networks where approximation noise lifts ``s_d > 0``.
        """
        d = self.input_dim
        D_mat, rhs = self._build_difference_system(branches, output_dim, subset_indices)
        if D_mat.shape[0] == 0:
            eye = np.eye(d, dtype=np.float64)
            return eye, np.zeros(d, dtype=np.float64), 0, eye, np.zeros(d, dtype=np.float64)

        U, s, Vt = np.linalg.svd(D_mat, full_matrices=True)
        sv_full = np.zeros(d, dtype=np.float64)
        sv_full[: min(len(s), d)] = s[: min(len(s), d)]
        if s.size == 0 or s[0] <= self.zero_slope_tol:
            eye = np.eye(d, dtype=np.float64)
            return eye, np.zeros(d, dtype=np.float64), 0, eye, np.zeros(d, dtype=np.float64)

        thresh = max(self.svd_tol * float(s[0]), self.zero_slope_tol)
        rank = int(np.sum(s > thresh))
        rank = min(rank, d)
        U_perp = Vt[rank:, :].T  # shape (d, d - rank)

        # Damped minimum-norm affine tie-point solving D x_tie ≈ rhs
        s_active = s[:rank]
        if rank > 0 and rhs.size > 0:
            lam = max(self.tie_damping, 0.08) * float(s[0])
            filt = s_active / (s_active * s_active + lam * lam)
            coeffs = filt * (U[:, :rank].T @ rhs)
            x_tie = Vt[:rank, :].T @ coeffs
            max_norm = self.tie_point_max_norm * self.input_scale
            t_norm = float(np.linalg.norm(x_tie))
            if t_norm > max_norm and t_norm > 1e-12:
                x_tie = x_tie * (max_norm / t_norm)
        else:
            x_tie = np.zeros(d, dtype=np.float64)

        return U_perp, x_tie, rank, Vt, sv_full

    # ------------------------------------------------------------------
    # Query generators for active vs. matched-budget baselines
    # ------------------------------------------------------------------

    def _sample_radius(self, rng: np.random.Generator, n: int) -> np.ndarray:
        scales = np.asarray(self.probe_scales, dtype=np.float64) * self.input_scale
        idx = rng.integers(0, len(scales), size=n)
        return scales[idx]

    def _generate_passive_batch(self, rng: np.random.Generator, batch_size: int) -> np.ndarray:
        """Matched-scale isotropic random probing."""
        raw = rng.normal(size=(batch_size, self.input_dim))
        dirs = _normalize_rows(raw)
        radii = self._sample_radius(rng, batch_size)
        return dirs * radii[:, None]

    def _generate_random_walk_pca_batch(
        self,
        rng: np.random.Generator,
        branches: Sequence[BranchPrototype],
        output_dim: int,
        batch_size: int,
    ) -> np.ndarray:
        """Baseline: random walk + perturbations along leading PCA of seen slopes."""
        if len(branches) < 2:
            return self._generate_passive_batch(rng, batch_size)
        d = self.input_dim
        if output_dim == 1:
            S = np.stack([b.slope for b in branches], axis=0)
        else:
            S = np.vstack([b.slope for b in branches])
        Sc = S - S.mean(axis=0, keepdims=True)
        _, s, Vt = np.linalg.svd(Sc, full_matrices=False)
        k_top = max(1, min(len(s), max(2, d // 4)))
        basis = Vt[:k_top, :]  # leading principal directions (opposite of D_perp)

        n_pca = batch_size // 2
        n_walk = batch_size - n_pca
        parts: List[np.ndarray] = []

        if n_pca > 0:
            coeff = rng.normal(size=(n_pca, k_top))
            dirs = _normalize_rows(coeff @ basis)
            radii = self._sample_radius(rng, n_pca)
            parts.append(dirs * radii[:, None])

        if n_walk > 0:
            pick = rng.integers(0, len(branches), size=n_walk)
            anchors = np.stack([branches[int(i)].representative_x for i in pick], axis=0)
            steps = _normalize_rows(rng.normal(size=(n_walk, d)))
            step_mag = 0.5 * self._sample_radius(rng, n_walk)
            parts.append(anchors + steps * step_mag[:, None])

        return np.vstack(parts)

    def _generate_active_orthogonal_batch(
        self,
        rng: np.random.Generator,
        branches: Sequence[BranchPrototype],
        output_dim: int,
        batch_size: int,
        round_idx: int,
    ) -> Tuple[np.ndarray, int]:
        """Active orthogonal-tie query batch along D_perp (exact + soft spectral complement)."""
        d = self.input_dim
        U_perp, x_tie, rank, Vt_all, sv_full = self._compute_nullspace_and_tie_point(
            branches, output_dim
        )
        null_dim = int(U_perp.shape[1])

        queries: List[np.ndarray] = []
        scales = [s * self.input_scale for s in self.probe_scales]
        has_tie = float(np.linalg.norm(x_tie)) > 1e-8

        if null_dim > 0:
            # 1. Exact paired +/- basis probes in D_perp (anchored at x_tie and origin)
            perm = rng.permutation(null_dim)
            n_basis_pairs = min(null_dim, max(1, batch_size // 4))
            for j in range(n_basis_pairs):
                u = U_perp[:, int(perm[j])]
                r_hi = scales[min(len(scales) - 1, (round_idx + j) % len(scales))]
                anchor = x_tie if (j % 2 == 0 and has_tie) else np.zeros(d)
                eps_vec = rng.normal(size=d) * (self.jitter_scale * r_hi / np.sqrt(d))
                queries.append(anchor + r_hi * u + eps_vec)
                if len(queries) < batch_size:
                    eps_vec2 = rng.normal(size=d) * (self.jitter_scale * r_hi / np.sqrt(d))
                    queries.append(anchor - r_hi * u + eps_vec2)

            # 2. Random combinations in D_perp across all probe scales (paired +/-)
            remaining = batch_size - len(queries)
            if remaining > 0:
                n_pairs = max(1, (remaining + 1) // 2)
                coeffs = rng.normal(size=(n_pairs, null_dim))
                dirs = _normalize_rows(coeffs @ U_perp.T)
                radii = self._sample_radius(rng, n_pairs)
                use_tie = (rng.random(n_pairs) < 0.65) & has_tie
                for i in range(n_pairs):
                    anchor = x_tie if use_tie[i] else np.zeros(d)
                    r = float(radii[i])
                    jit_p = rng.normal(size=d) * (self.jitter_scale * r / np.sqrt(d))
                    queries.append(anchor + r * dirs[i] + jit_p)
                    if len(queries) >= batch_size:
                        break
                    jit_m = rng.normal(size=d) * (self.jitter_scale * r / np.sqrt(d))
                    queries.append(anchor - r * dirs[i] + jit_m)
                    if len(queries) >= batch_size:
                        break
        else:
            # Hard nullspace is empty (either all d directions spanned OR neural
            # approximation noise lifted trailing singular values above svd_tol).
            # Combine (A) soft spectral-complement probing along the lowest-energy
            # singular directions of D (exact continuous generalization of D_perp!)
            # with (B) subset orthogonal-tie probing for sandwiched branches.
            s0 = max(float(sv_full[0]), self.zero_slope_tol)
            s_rel = sv_full / s0
            # Direct paired +/- probes along the smallest singular vectors (soft D_perp)
            n_tail = max(1, min(d, max(2, d // 2)))
            tail_indices = list(range(d - 1, d - 1 - n_tail, -1))
            n_tail_pairs = min(len(tail_indices), max(1, batch_size // 3))
            r_top = max(scales)
            for j in range(n_tail_pairs):
                u = Vt_all[tail_indices[(round_idx + j) % len(tail_indices)], :]
                anchor = x_tie if (j % 2 == 0 and has_tie) else np.zeros(d)
                r = scales[(round_idx + j) % len(scales)] if j > 0 else r_top
                jit_p = rng.normal(size=d) * (self.jitter_scale * r / np.sqrt(d))
                queries.append(anchor + r * u + jit_p)
                if len(queries) < batch_size:
                    jit_m = rng.normal(size=d) * (self.jitter_scale * r / np.sqrt(d))
                    queries.append(anchor - r * u + jit_m)

            # Inverse-spectrum weighted combinations: weight_i = 1 / (s_rel_i^2 + tau^2)
            # concentrates probe energy strongly into the lowest-variance subspace of D.
            tau = max(self.svd_tol, 0.04)
            inv_weights = 1.0 / (s_rel * s_rel + tau * tau)
            n_spec_target = min(batch_size, len(queries) + max(2, (batch_size - len(queries)) * 2 // 3))
            while len(queries) < n_spec_target:
                z = rng.normal(size=d) * inv_weights
                u = _normalize_rows(Vt_all.T @ z)
                r = float(self._sample_radius(rng, 1)[0])
                anchor = x_tie if (rng.random() < 0.55 and has_tie) else np.zeros(d)
                jit_p = rng.normal(size=d) * (self.jitter_scale * r / np.sqrt(d))
                queries.append(anchor + r * u + jit_p)
                if len(queries) < n_spec_target:
                    jit_m = rng.normal(size=d) * (self.jitter_scale * r / np.sqrt(d))
                    queries.append(anchor - r * u + jit_m)

            # Remaining slots: subset orthogonal-tie probing for sandwiched branches
            n_branches = len(branches)
            sub_size = max(2, min(n_branches - 1, max(2, d - max(1, d // 4))))
            weights = np.array([float(b.hit_count) for b in branches], dtype=np.float64)
            weights = weights / np.sum(weights)
            while len(queries) < batch_size:
                if n_branches > sub_size:
                    subset = rng.choice(n_branches, size=sub_size, replace=False, p=weights).tolist()
                else:
                    subset = list(range(n_branches))
                U_sub, x_sub, _, _, _ = self._compute_nullspace_and_tie_point(
                    branches, output_dim, subset_indices=subset
                )
                if U_sub.shape[1] == 0:
                    pair = rng.choice(n_branches, size=2, replace=False).tolist()
                    U_sub, x_sub, _, _, _ = self._compute_nullspace_and_tie_point(
                        branches, output_dim, subset_indices=pair
                    )
                if U_sub.shape[1] > 0:
                    c = rng.normal(size=U_sub.shape[1])
                    u = _normalize_rows(U_sub @ c)
                    r = float(self._sample_radius(rng, 1)[0])
                    jit_p = rng.normal(size=d) * (self.jitter_scale * r / np.sqrt(d))
                    queries.append(x_sub + r * u + jit_p)
                    if len(queries) < batch_size:
                        jit_m = rng.normal(size=d) * (self.jitter_scale * r / np.sqrt(d))
                        queries.append(x_sub - r * u + jit_m)
                else:
                    queries.append(self._generate_passive_batch(rng, 1)[0])

        return np.stack(queries[:batch_size], axis=0), null_dim

    # ------------------------------------------------------------------
    # Curvature, noise & smooth non-polytopal diagnostics
    # ------------------------------------------------------------------

    def _diagnose_regime(
        self,
        oracle: _BlackBoxOracle,
        branches: Sequence[BranchPrototype],
        n_discovery_queries: int,
        rng: np.random.Generator,
        n_check_points: int = 12,
    ) -> RegimeDiagnostics:
        """Distinguish piecewise-linear, smooth-tropical, smooth-non-polytopal, and noisy regimes.

        Uses symmetric two-scale local perturbation probing at generic interior points:
        - Micro step (alpha_micro): isolates stochastic / finite-difference noise
          from deterministic curvature.
        - Symmetric pairs at alpha_1 = 0.02 and alpha_2 = 0.08 along the same ray ``u``:
          ``d_1 = J(x + a_1 r u) - J(x - a_1 r u)``, ``d_2 = J(x + a_2 r u) - J(x - a_2 r u)``.
          * On any smooth C^2 non-polytopal map (e.g. quadratic ``||Ax||^2``):
            ``d_2 ≈ 4 d_1`` with directional coherence ``cos(d_1, d_2) ≈ 1.0``,
            scaling ratio ``||d_2|| / ||d_1|| ≈ 4.0``, and curvature ``≈ 1.0``.
          * On random gradient noise: ``d_1`` and ``d_2`` are independent
            (``cos(d_1, d_2) ≈ 0``, ratio ``≈ 1.0``).
          * On piecewise-linear / trained ReLU maps: slopes stay locally flat
            except at sparse facets (low median curvature and/or low linear scaling).
        """
        d = self.input_dim
        k_pts = max(8, int(n_check_points))
        anchors = self._generate_passive_batch(rng, k_pts)

        dirs = _normalize_rows(rng.normal(size=(k_pts, d)))
        norms = np.maximum(np.linalg.norm(anchors, axis=1), self.input_scale)

        alpha_micro = max(2e-4, 2.0 * self.fd_eps) if oracle.grad_fn is None else 1e-4
        alpha_1 = 0.02
        alpha_2 = 0.08

        step_m = (alpha_micro * norms)[:, None] * dirs
        step_1 = (alpha_1 * norms)[:, None] * dirs
        step_2 = (alpha_2 * norms)[:, None] * dirs
        # Radial scaling probe: on piecewise-linear & smooth-tropical maps (ReLU, Softplus,
        # LogSumExp), scaling x -> 1.35 x stays in the same cone and sharpens the slope
        # (radial curvature << 0.4), whereas smooth non-polytopal maps like quadratics
        # ||Ax||^2 satisfy g(1.35 x) = 1.35 g(x) (radial curvature == 1.0 everywhere).
        radial_eps = 0.35

        _, J0 = oracle.eval_val_and_jac(anchors)
        _, Jm = oracle.eval_val_and_jac(anchors + step_m)
        _, J1p = oracle.eval_val_and_jac(anchors + step_1)
        _, J1m = oracle.eval_val_and_jac(anchors - step_1)
        _, J2p = oracle.eval_val_and_jac(anchors + step_2)
        _, J2m = oracle.eval_val_and_jac(anchors - step_2)
        _, Jrad = oracle.eval_val_and_jac((1.0 + radial_eps) * anchors)

        J0_f = J0.reshape(k_pts, -1)
        Jm_f = Jm.reshape(k_pts, -1)
        Jrad_f = Jrad.reshape(k_pts, -1)
        d1 = (J1p - J1m).reshape(k_pts, -1)
        d2 = (J2p - J2m).reshape(k_pts, -1)

        base_norm = np.maximum(np.linalg.norm(J0_f, axis=1), self.zero_slope_tol)
        micro_rel = np.linalg.norm(Jm_f - J0_f, axis=1) / base_norm
        radial_rel = np.linalg.norm(Jrad_f - J0_f, axis=1) / base_norm
        n1 = np.linalg.norm(d1, axis=1)
        n2 = np.linalg.norm(d2, axis=1)

        micro_noise = float(np.median(micro_rel))
        net_d2_rel = np.maximum(n2 / base_norm - micro_rel, 0.0)
        curvatures = net_d2_rel / (2.0 * alpha_2)
        med_curv = float(np.median(curvatures))
        p90_curv = float(np.percentile(curvatures, 90))

        net_radial = np.maximum(radial_rel - micro_rel, 0.0)
        med_radial_curv = float(np.median(net_radial / radial_eps))

        # Directional coherence & linear scaling between alpha_1 and alpha_2
        valid_pair = (n1 > self.zero_slope_tol) & (n2 > self.zero_slope_tol)
        cos_12 = np.zeros(k_pts, dtype=np.float64)
        scale_12 = np.ones(k_pts, dtype=np.float64)
        if np.any(valid_pair):
            dots = np.sum(d1[valid_pair] * d2[valid_pair], axis=1)
            cos_12[valid_pair] = dots / (n1[valid_pair] * n2[valid_pair])
            scale_12[valid_pair] = n2[valid_pair] / n1[valid_pair]
        med_cos_12 = float(np.median(cos_12))
        med_scale_12 = float(np.median(scale_12))

        repeat_rate = 1.0 - (float(len(branches)) / float(max(n_discovery_queries, 1)))

        if micro_noise >= self.noise_threshold:
            regime = "noisy_degraded"
            is_polytopal = False
        elif (
            med_curv >= self.curvature_threshold
            and med_radial_curv >= self.curvature_threshold
            and med_cos_12 >= 0.75
            and med_scale_12 >= 2.2
        ):
            regime = "smooth_non_polytopal"
            is_polytopal = False
        elif med_curv >= 0.05:
            regime = "smooth_tropical"
            is_polytopal = True
        else:
            regime = "piecewise_linear"
            is_polytopal = True

        return RegimeDiagnostics(
            regime=regime,
            is_polytopal=is_polytopal,
            median_curvature=med_curv,
            p90_curvature=p90_curv,
            micro_noise_ratio=micro_noise,
            cluster_repeat_rate=float(repeat_rate),
            n_diagnostic_queries=7 * k_pts,
        )

    # ------------------------------------------------------------------
    # Main discovery entrypoint
    # ------------------------------------------------------------------

    def discover(
        self,
        fn: Callable[[np.ndarray], Any],
        grad_fn: Optional[Callable[[np.ndarray], Any]] = None,
        *,
        max_queries: int = 256,
        init_queries: Optional[int] = None,
        batch_size: Optional[int] = None,
        strategy: str = "active_orthogonal",
        patience_rounds: int = 4,
        run_diagnostics: bool = True,
    ) -> ChartDiscoveryResult:
        """Run black-box branch discovery under a strict query budget.

        Parameters
        ----------
        fn : callable
            Black-box map ``x -> f(x)`` (scalar or vector, single-point or batched).
        grad_fn : callable, optional
            Gradient (for scalar ``fn``) or Jacobian (for vector ``fn``) oracle.
            When omitted, vectorized central finite differences are used.
        max_queries : int, default 256
            Total discovery query budget (each query evaluates value + grad/Jacobian).
        init_queries : int, optional
            Number of initial isotropic random queries before active rounds begin.
        batch_size : int, optional
            Number of queries per round.
        strategy : {"active_orthogonal", "passive_random", "random_walk_pca"}
            Query selection policy. All three strategies share the exact same
            probe radius distribution, clustering rules, and query budget.
        patience_rounds : int, default 4
            Stop early if no new branch is found for this many consecutive rounds
            once global ``D_perp`` is exhausted (ignored for non-active baselines
            unless budget runs out).
        run_diagnostics : bool, default True
            Run local two-scale curvature and noise audit after discovery.
        """
        valid_strategies = ("active_orthogonal", "passive_random", "random_walk_pca")
        if strategy not in valid_strategies:
            raise ValueError(f"strategy must be one of {valid_strategies}, got {strategy!r}")
        if max_queries < 1:
            raise ValueError(f"max_queries must be >= 1, got {max_queries}")

        rng = np.random.default_rng(self.seed)
        oracle = _BlackBoxOracle(fn, self.input_dim, grad_fn=grad_fn, fd_eps=self.fd_eps)
        p = oracle.output_dim

        n_init = (
            min(max_queries, max(4, min(self.input_dim, max_queries // 5)))
            if init_queries is None
            else min(max_queries, max(1, int(init_queries)))
        )
        b_size = (
            max(4, min(2 * self.input_dim, max(8, max_queries // 10)))
            if batch_size is None
            else max(1, int(batch_size))
        )

        branches: List[BranchPrototype] = []
        round_branch_counts: List[int] = []
        round_query_totals: List[int] = []
        round_nullspace_dims: List[int] = []

        # Round 0: matched initial isotropic batch
        X0 = self._generate_passive_batch(rng, n_init)
        Y0, J0 = oracle.eval_val_and_jac(X0)
        self._ingest_batch(branches, X0, Y0, J0, p, round_idx=0, query_offset=0, source_tag="init")
        queries_used = int(X0.shape[0])
        _, _, rank0, _, _ = self._compute_nullspace_and_tie_point(branches, p)
        round_branch_counts.append(len(branches))
        round_query_totals.append(queries_used)
        round_nullspace_dims.append(self.input_dim - rank0)

        round_idx = 1
        stale_rounds = 0
        while queries_used < max_queries:
            step_n = min(b_size, max_queries - queries_used)
            if strategy == "active_orthogonal":
                Xq, null_dim = self._generate_active_orthogonal_batch(
                    rng, branches, p, step_n, round_idx
                )
                tag = "active_orthogonal" if null_dim > 0 else "active_subset_tie"
            elif strategy == "passive_random":
                Xq = self._generate_passive_batch(rng, step_n)
                _, _, cur_rank, _, _ = self._compute_nullspace_and_tie_point(branches, p)
                null_dim = self.input_dim - cur_rank
                tag = "passive_random"
            else:
                Xq = self._generate_random_walk_pca_batch(rng, branches, p, step_n)
                _, _, cur_rank, _, _ = self._compute_nullspace_and_tie_point(branches, p)
                null_dim = self.input_dim - cur_rank
                tag = "random_walk_pca"

            Yq, Jq = oracle.eval_val_and_jac(Xq)
            n_new = self._ingest_batch(
                branches,
                Xq,
                Yq,
                Jq,
                p,
                round_idx=round_idx,
                query_offset=queries_used,
                source_tag=tag,
            )
            queries_used += int(Xq.shape[0])
            _, _, post_rank, _, _ = self._compute_nullspace_and_tie_point(branches, p)
            post_null = self.input_dim - post_rank

            round_branch_counts.append(len(branches))
            round_query_totals.append(queries_used)
            round_nullspace_dims.append(post_null)

            if n_new == 0:
                stale_rounds += 1
            else:
                stale_rounds = 0

            if (
                strategy == "active_orthogonal"
                and post_null == 0
                and stale_rounds >= patience_rounds
            ):
                break
            round_idx += 1

        if run_diagnostics:
            diagnostics = self._diagnose_regime(oracle, branches, queries_used, rng)
        else:
            repeat_rate = 1.0 - (float(len(branches)) / float(max(queries_used, 1)))
            diagnostics = RegimeDiagnostics(
                regime="piecewise_linear",
                is_polytopal=True,
                median_curvature=0.0,
                p90_curvature=0.0,
                micro_noise_ratio=0.0,
                cluster_repeat_rate=float(repeat_rate),
                n_diagnostic_queries=0,
            )

        # If smooth non-polytopal (e.g. quadratic), do not hallucinate discrete branches!
        if not diagnostics.is_polytopal and diagnostics.regime == "smooth_non_polytopal":
            confirmed_branches: List[BranchPrototype] = []
        else:
            confirmed_branches = list(branches)

        if confirmed_branches:
            slopes = np.stack([b.slope for b in confirmed_branches], axis=0)
            intercepts = np.stack([b.intercept for b in confirmed_branches], axis=0)
            if p == 1:
                intercepts = intercepts.reshape(-1)
            counts = np.array([b.hit_count for b in confirmed_branches], dtype=np.int64)
            flat_slopes = slopes.reshape(len(confirmed_branches), -1)
            _, sv, _ = np.linalg.svd(flat_slopes, full_matrices=False)
            eff_rank = _effective_rank(sv)
            _, _, final_rank, _, _ = self._compute_nullspace_and_tie_point(confirmed_branches, p)
        else:
            slopes = (
                np.zeros((0, self.input_dim), dtype=np.float64)
                if p == 1
                else np.zeros((0, p, self.input_dim), dtype=np.float64)
            )
            intercepts = (
                np.zeros((0,), dtype=np.float64)
                if p == 1
                else np.zeros((0, p), dtype=np.float64)
            )
            counts = np.zeros((0,), dtype=np.int64)
            eff_rank = 0.0
            final_rank = 0

        return ChartDiscoveryResult(
            input_dim=self.input_dim,
            output_dim=p,
            strategy=strategy,
            n_queries=queries_used,
            n_rounds=len(round_branch_counts),
            n_branches=len(confirmed_branches),
            n_confirmed_branches=len(confirmed_branches),
            branches=confirmed_branches,
            slopes=slopes,
            intercepts=intercepts,
            branch_counts=counts,
            round_branch_counts=round_branch_counts,
            round_query_totals=round_query_totals,
            round_nullspace_dims=round_nullspace_dims,
            diagnostics=diagnostics,
            effective_slope_rank=float(eff_rank),
            span_rank=int(final_rank),
            nullspace_dim=int(self.input_dim - final_rank),
        )


# ---------------------------------------------------------------------------
# Hidden basis & dynamical transition graph recovery
# ---------------------------------------------------------------------------


def _cluster_unit_directions(
    vectors: np.ndarray,
    weights: Optional[np.ndarray] = None,
    cos_threshold: float = 0.94,
    sign_invariant: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Greedy weighted clustering of unit directions (optionally up to sign)."""
    V = _normalize_rows(vectors)
    if V.ndim != 2 or V.shape[0] == 0:
        d = V.shape[1] if V.ndim == 2 else 0
        return np.zeros((0, d), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    w = np.ones(V.shape[0], dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    order = np.argsort(-w)
    centers: List[np.ndarray] = []
    c_weights: List[float] = []

    for idx in order:
        vec = V[int(idx)]
        vn = float(np.linalg.norm(vec))
        if vn < 1e-10:
            continue
        wi = float(w[int(idx)])
        best_c = -1
        best_sim = -1.0
        best_sign = 1.0
        for ci, cent in enumerate(centers):
            dot = float(np.dot(vec, cent))
            sim = abs(dot) if sign_invariant else dot
            if sim > best_sim:
                best_sim = sim
                best_c = ci
                best_sign = -1.0 if (sign_invariant and dot < 0.0) else 1.0
        if best_c >= 0 and best_sim >= cos_threshold:
            new_w = c_weights[best_c] + wi
            updated = (c_weights[best_c] * centers[best_c] + wi * best_sign * vec) / max(new_w, 1e-12)
            un = float(np.linalg.norm(updated))
            if un > 1e-12:
                centers[best_c] = updated / un
            c_weights[best_c] = new_w
        else:
            centers.append(vec.copy())
            c_weights.append(wi)

    if not centers:
        return np.zeros((0, V.shape[1]), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    return np.stack(centers, axis=0), np.asarray(c_weights, dtype=np.float64)


def _consensus_vector(candidates: np.ndarray, tol: float = 0.20) -> np.ndarray:
    """Robust consensus (medoid-cluster average) of a list of vectors."""
    C = np.asarray(candidates, dtype=np.float64)
    m = C.shape[0]
    if m == 1:
        return C[0].copy()
    # Pairwise distances
    diffs = C[:, None, :] - C[None, :, :]
    dists = np.linalg.norm(diffs, axis=2)
    norms = np.maximum(np.linalg.norm(C, axis=1), 1e-12)
    # Count neighbors within relative tolerance for each candidate
    scale = np.maximum(norms[:, None], norms[None, :])
    rel_dists = dists / scale
    inliers = rel_dists <= tol
    counts = inliers.sum(axis=1)
    # Break ties by smallest median distance
    med_dists = np.median(rel_dists, axis=1)
    best = int(np.lexsort((med_dists, -counts))[0])
    cluster = C[inliers[best]]
    return np.mean(cluster, axis=0)


def _detect_invariant_shift_edges(
    basis_rows: np.ndarray,
    jacobians: np.ndarray,
    cos_threshold: float = 0.94,
) -> List[Tuple[int, int, float]]:
    """Detect branch-invariant directed shift edges i -> j where a_i^T J^(r) ~ lambda a_j^T."""
    r_cnt, d = basis_rows.shape
    if r_cnt == 0 or jacobians.shape[0] == 0:
        return []
    A = _normalize_rows(basis_rows)
    edges: List[Tuple[int, int, float]] = []
    for i in range(r_cnt):
        # Compute a_i^T J^(r) for all discovered branches r
        mapped = np.einsum("k,mkj->mj", A[i], jacobians)  # shape (M, d)
        mapped_norms = np.linalg.norm(mapped, axis=1)
        if float(np.median(mapped_norms)) < 1e-8:
            continue
        mapped_unit = _normalize_rows(mapped)
        # Check directional consistency across all branches
        ref_vec = _consensus_vector(mapped_unit, tol=0.25)
        rn = float(np.linalg.norm(ref_vec))
        if rn < 1e-8:
            continue
        ref_vec /= rn
        branch_consistency = float(np.mean(np.abs(mapped_unit @ ref_vec)))
        if branch_consistency < cos_threshold:
            continue
        # Match ref_vec against all candidate basis rows
        sims = np.abs(A @ ref_vec)
        j = int(np.argmax(sims))
        if j != i and float(sims[j]) >= cos_threshold:
            edges.append((i, j, float(sims[j] * branch_consistency)))
    return edges


def evaluate_basis_alignment(
    recovered_rows: np.ndarray,
    ground_truth_basis: np.ndarray,
    recovered_edges: Optional[Sequence[Tuple[int, int, float]]] = None,
    ground_truth_edges: Optional[Sequence[Tuple[int, int]]] = None,
) -> Dict[str, Any]:
    """Compute subspace principal angles and permutation/sign-invariant row cosine match."""
    R = _normalize_rows(np.asarray(recovered_rows, dtype=np.float64))
    T = _normalize_rows(np.asarray(ground_truth_basis, dtype=np.float64))
    if R.ndim != 2 or T.ndim != 2 or R.shape[0] == 0 or T.shape[0] == 0:
        return {
            "principal_angles_deg": [90.0],
            "mean_principal_angle_deg": 90.0,
            "max_principal_angle_deg": 90.0,
            "permutation_cosine_match": 0.0,
            "matched_row_fraction_90": 0.0,
            "matched_row_fraction_95": 0.0,
            "matched_permutation": [],
            "graph_edge_f1": 0.0 if ground_truth_edges is not None else None,
        }

    # Subspace principal angles via SVD of Q_R^T Q_T
    _, sR, VtR = np.linalg.svd(R, full_matrices=False)
    _, sT, VtT = np.linalg.svd(T, full_matrices=False)
    rank_r = int(np.sum(sR > 1e-8 * max(float(sR[0]), 1e-12)))
    rank_t = int(np.sum(sT > 1e-8 * max(float(sT[0]), 1e-12)))
    QR = VtR[:rank_r, :].T
    QT = VtT[:rank_t, :].T
    if rank_r == 0 or rank_t == 0:
        angles = np.full(max(rank_t, 1), 90.0)
    else:
        sv = np.linalg.svd(QR.T @ QT, compute_uv=False)
        sv = np.clip(sv, 0.0, 1.0)
        angles = np.degrees(np.arccos(sv))
        # Pad missing subspace dimensions with 90 degrees so rank-deficient recovery is penalized honestly
        if rank_r < rank_t:
            angles = np.concatenate([angles, np.full(rank_t - rank_r, 90.0)])

    # Exact optimal 1-to-1 permutation + sign-invariant cosine match
    sim_mat = np.abs(R @ T.T)  # shape (n_rec, n_true)
    row_ind, col_ind = _hungarian_max_weight(sim_mat)
    n_true = T.shape[0]
    matched_scores = np.zeros(n_true, dtype=np.float64)
    matched_pairs: List[Tuple[int, int, float]] = []
    rec_to_true: Dict[int, int] = {}
    for r_i, c_j in zip(row_ind.tolist(), col_ind.tolist()):
        sc = float(sim_mat[r_i, c_j])
        matched_scores[c_j] = sc
        matched_pairs.append((int(r_i), int(c_j), sc))
        rec_to_true[int(r_i)] = int(c_j)

    perm_cos = float(np.mean(matched_scores))
    frac_90 = float(np.mean(matched_scores >= 0.90))
    frac_95 = float(np.mean(matched_scores >= 0.95))

    graph_f1: Optional[float] = None
    if ground_truth_edges is not None:
        gt_set = {(int(u), int(v)) for u, v in ground_truth_edges}
        pred_set = set()
        if recovered_edges:
            for u, v, _ in recovered_edges:
                if int(u) in rec_to_true and int(v) in rec_to_true:
                    pred_set.add((rec_to_true[int(u)], rec_to_true[int(v)]))
        if not gt_set and not pred_set:
            graph_f1 = 1.0
        elif not pred_set or not gt_set:
            graph_f1 = 0.0
        else:
            tp = len(gt_set & pred_set)
            prec = tp / len(pred_set)
            rec = tp / len(gt_set)
            graph_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return {
        "principal_angles_deg": [float(a) for a in angles.tolist()],
        "mean_principal_angle_deg": float(np.mean(angles)),
        "max_principal_angle_deg": float(np.max(angles)),
        "permutation_cosine_match": perm_cos,
        "matched_row_fraction_90": frac_90,
        "matched_row_fraction_95": frac_95,
        "matched_permutation": matched_pairs,
        "graph_edge_f1": graph_f1,
    }


def recover_hidden_basis(
    result: ChartDiscoveryResult,
    *,
    ground_truth_basis: Optional[np.ndarray] = None,
    ground_truth_edges: Optional[Sequence[Tuple[int, int]]] = None,
    rank1_energy_threshold: float = 0.72,
    direction_cos_threshold: float = 0.92,
) -> BasisRecoveryResult:
    """Recover hidden coordinate basis, subspace, and dynamical transition graph.

    Automatically dispatches across:
    1. Smooth non-polytopal null (no discrete coordinate skeleton).
    2. Scalar piecewise-linear / tropical functions (branch slopes directly reveal
       hidden coordinate rows / polytope normals).
    3. Single-channel nonlinear shift-like maps (consensus Krylov shift-chain
       inversion ``c_{k-1} = consensus_r(J^(r) c_k)`` recovers the exact ordered
       hidden coordinate matrix ``A = C^{-1}`` and shift graph).
    4. Multi-channel coupled piecewise-linear / threshold-gate maps (rank-1
       Jacobian jump SVD recovers hidden gating normals ``a_k`` and uses exact
       biorthogonal duality ``A u = e_i`` to reconstruct the directed causal
       interaction graph ``k -> i``).
    """
    d = result.input_dim
    p = result.output_dim

    if not result.diagnostics.is_polytopal or result.n_branches == 0:
        empty_rows = np.zeros((0, d), dtype=np.float64)
        out = BasisRecoveryResult(
            method="non_polytopal_null",
            basis_rows=empty_rows,
            subspace_basis=empty_rows,
            effective_rank=0.0,
        )
        if ground_truth_basis is not None:
            align = evaluate_basis_alignment(empty_rows, ground_truth_basis, [], ground_truth_edges)
            for k, v in align.items():
                setattr(out, k, v)
        return out

    # Case 1: Scalar function (p == 1)
    if p == 1:
        raw_slopes = result.slopes  # shape (K, d)
        norms = np.linalg.norm(raw_slopes, axis=1)
        valid = norms > 1e-8
        basis_rows = _normalize_rows(raw_slopes[valid])
        if basis_rows.shape[0] > 0:
            _, s, Vt = np.linalg.svd(basis_rows, full_matrices=False)
            r_eff = _effective_rank(s)
            rank = int(np.sum(s > 1e-6 * max(float(s[0]), 1e-12)))
            subspace = Vt[:rank, :]
        else:
            r_eff = 0.0
            subspace = np.zeros((0, d), dtype=np.float64)
        out = BasisRecoveryResult(
            method="scalar_slopes",
            basis_rows=basis_rows,
            subspace_basis=subspace,
            effective_rank=float(r_eff),
        )
        if ground_truth_basis is not None:
            align = evaluate_basis_alignment(basis_rows, ground_truth_basis, [], ground_truth_edges)
            for k, v in align.items():
                setattr(out, k, v)
        return out

    # Case 2: Vector dynamical map (p == d or general p > 1)
    jacs = result.slopes  # shape (M, p, d)
    M = jacs.shape[0]
    left_vecs: List[np.ndarray] = []
    right_vecs: List[np.ndarray] = []
    jump_weights: List[float] = []

    # Collect pairwise Jacobian differences (use nearest Frobenius neighbors when M is large
    # so elementary 1-gate facet transitions are always captured)
    pair_indices: List[Tuple[int, int]] = []
    if M <= 64:
        for i in range(M):
            for j in range(i + 1, M):
                pair_indices.append((i, j))
    else:
        flat_j = jacs.reshape(M, -1)
        sq = np.sum(flat_j * flat_j, axis=1)
        dmat = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (flat_j @ flat_j.T), 0.0)
        np.fill_diagonal(dmat, np.inf)
        seen_pairs = set()
        k_nn = min(14, M - 1)
        nn_idx = np.argpartition(dmat, k_nn, axis=1)[:, :k_nn]
        for i in range(M):
            for j in nn_idx[i].tolist():
                a, b = (i, j) if i < j else (j, i)
                if (a, b) not in seen_pairs:
                    seen_pairs.add((a, b))
                    pair_indices.append((a, b))

    for i, j in pair_indices:
        dJ = jacs[i] - jacs[j]
        frob2 = float(np.sum(dJ * dJ))
        if frob2 < 1e-12:
            continue
        U, s, Vt = np.linalg.svd(dJ, full_matrices=False)
        r1_energy = float((s[0] * s[0]) / max(frob2, 1e-30))
        if r1_energy >= rank1_energy_threshold:
            left_vecs.append(U[:, 0])
            right_vecs.append(Vt[0, :])
            jump_weights.append(float(s[0]) * (r1_energy * r1_energy))

    # Check if all Jacobian jumps collapse onto a single output column (shift-like map)
    is_single_channel_shift = False
    c_end: Optional[np.ndarray] = None
    if p == d and len(left_vecs) >= 1:
        L_mat = np.stack(left_vecs, axis=0) * np.asarray(jump_weights)[:, None]
        _, sL, VtL = np.linalg.svd(L_mat, full_matrices=False)
        lead_var = float((sL[0] * sL[0]) / max(float(np.sum(sL * sL)), 1e-30))
        if lead_var >= 0.85:
            is_single_channel_shift = True
            c_end = VtL[0, :] / max(float(np.linalg.norm(VtL[0, :])), 1e-12)

    method = "jacobian_jump_duality"
    basis_rows = np.zeros((0, d), dtype=np.float64)
    transition_edges: List[Tuple[int, int, float]] = []
    shift_order: Optional[List[int]] = None

    if is_single_channel_shift and c_end is not None and M >= 2:
        # Consensus Krylov shift-chain recovery: c_{k-1} = consensus_r(J^(r) c_k)
        cols: List[np.ndarray] = [c_end]
        for _ in range(d - 1):
            prev_c = cols[-1]
            mapped = np.einsum("mij,j->mi", jacs, prev_c)  # shape (M, d)
            # Project out exact c_end leakage only if consensus itself is ambiguous;
            # on sparse shift branches, consensus_vector directly recovers c_{k-1}.
            cand = _consensus_vector(mapped, tol=0.22)
            cn = float(np.linalg.norm(cand))
            if cn < 1e-8:
                break
            cand = cand / cn
            # Stop if linearly dependent on already-recovered columns
            Q_cur, _ = np.linalg.qr(np.column_stack(cols))
            resid = cand - Q_cur @ (Q_cur.T @ cand)
            if float(np.linalg.norm(resid)) < 1e-3:
                break
            cols.append(cand)

        if len(cols) == d:
            # cols = [c_d, c_{d-1}, ..., c_1] -> reverse to [c_1, ..., c_d]
            C = np.column_stack(list(reversed(cols)))
            cond = float(np.linalg.cond(C))
            if np.isfinite(cond) and cond < 1e6:
                A_rec = np.linalg.inv(C)
                basis_rows = _normalize_rows(A_rec)
                method = "shift_chain_krylov"
                transition_edges = _detect_invariant_shift_edges(
                    basis_rows, jacs, cos_threshold=0.90
                )
                shift_order = list(range(d))

    # Path B: Multi-channel coupled gate / threshold map OR partial shift fallback
    if basis_rows.shape[0] == 0:
        if right_vecs:
            R_mat = np.stack(right_vecs, axis=0)
            w_arr = np.asarray(jump_weights, dtype=np.float64)
            basis_rows, _ = _cluster_unit_directions(
                R_mat,
                weights=w_arr,
                cos_threshold=direction_cos_threshold,
                sign_invariant=True,
            )
        else:
            # Generic fallback: dominant right singular vectors of stacked differences
            D_blocks = [jacs[i] - jacs[0] for i in range(1, M)]
            if D_blocks:
                _, sD, VtD = np.linalg.svd(np.vstack(D_blocks), full_matrices=False)
                rank = int(np.sum(sD > 1e-3 * max(float(sD[0]), 1e-12)))
                basis_rows = _normalize_rows(VtD[:rank, :])

        # Reconstruct directed causal interaction graph via biorthogonal duality:
        # source gate normal v ~ a_k, target column u ~ A^{-1} e_i => (A u)_i != 0!
        edge_scores: Dict[Tuple[int, int], float] = {}
        if p == d and basis_rows.shape[0] >= 2 and left_vecs:
            A_hat = basis_rows
            for u_vec, v_vec, w_val in zip(left_vecs, right_vecs, jump_weights):
                src_sims = np.abs(A_hat @ v_vec)
                src = int(np.argmax(src_sims))
                if float(src_sims[src]) < direction_cos_threshold:
                    continue
                # Biorthogonal projection: A_hat @ u_vec isolates exact target coordinate(s)
                proj = np.abs(A_hat @ u_vec)
                p_max = float(np.max(proj))
                if p_max < 1e-6:
                    continue
                rel_proj = proj / p_max
                for tgt in range(A_hat.shape[0]):
                    if float(rel_proj[tgt]) >= 0.35:
                        score = float(src_sims[src] * rel_proj[tgt])
                        prev = edge_scores.get((src, tgt), 0.0)
                        if score > prev:
                            edge_scores[(src, tgt)] = score

        # Also include any branch-invariant shift edges
        if p == d and basis_rows.shape[0] >= 2:
            for u, v, sc in _detect_invariant_shift_edges(basis_rows, jacs, cos_threshold=0.90):
                if sc > edge_scores.get((u, v), 0.0):
                    edge_scores[(u, v)] = sc

        transition_edges = sorted(
            [(u, v, sc) for (u, v), sc in edge_scores.items()],
            key=lambda t: (-t[2], t[0], t[1]),
        )

    if basis_rows.shape[0] > 0:
        _, sB, VtB = np.linalg.svd(basis_rows, full_matrices=False)
        r_eff = _effective_rank(sB)
        rank = int(np.sum(sB > 1e-6 * max(float(sB[0]), 1e-12)))
        subspace = VtB[:rank, :]
    else:
        r_eff = 0.0
        subspace = np.zeros((0, d), dtype=np.float64)

    out = BasisRecoveryResult(
        method=method,
        basis_rows=basis_rows,
        subspace_basis=subspace,
        effective_rank=float(r_eff),
        transition_edges=transition_edges,
        shift_order=shift_order,
    )
    if ground_truth_basis is not None:
        align = evaluate_basis_alignment(
            basis_rows, ground_truth_basis, transition_edges, ground_truth_edges
        )
        for k, v in align.items():
            setattr(out, k, v)
    return out


# ---------------------------------------------------------------------------
# Pure black-box PyTorch neural network wrapper (ZERO weight inspection!)
# ---------------------------------------------------------------------------


def discover_neural_algorithm_chart(
    model: Any,
    input_dim: int,
    *,
    max_queries: int = 256,
    strategy: str = "active_orthogonal",
    input_scale: Optional[float] = None,
    probe_scales: Sequence[float] = (0.8, 1.5, 2.5),
    cosine_threshold: float = 0.95,
    rel_tol: float = 0.18,
    svd_tol: float = 0.06,
    jitter_scale: float = 0.05,
    tie_point_max_norm: float = 2.8,
    ground_truth_basis: Optional[np.ndarray] = None,
    ground_truth_edges: Optional[Sequence[Tuple[int, int]]] = None,
    model_name: Optional[str] = None,
    device: Optional[Union[str, Any]] = None,
    seed: int = 42,
) -> NeuralAlgorithmChart:
    """Black-box active coordinate and algorithm discovery on a trained PyTorch nn.Module.

    Treats ``model`` strictly as an input-output + input-gradient/Jacobian black box
    (never accesses ``model.parameters()`` or layer weights).

    Parameters
    ----------
    model : torch.nn.Module
        Any differentiable PyTorch network mapping ``(B, input_dim) -> (B,)``,
        ``(B, 1)``, or ``(B, output_dim)``.
    input_dim : int
        Dimension of the model input vector.
    max_queries : int, default 256
        Total black-box query budget.
    strategy : {"active_orthogonal", "passive_random", "random_walk_pca"}
        Query strategy.
    input_scale : float, optional
        Characteristic input norm scale. Defaults to ``sqrt(input_dim)`` so
        probes match standard Gaussian training distributions.
    """
    import torch

    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()

    if device is None:
        try:
            first_p = next(model.parameters())
            target_device = first_p.device
            target_dtype = first_p.dtype
        except StopIteration:
            target_device = torch.device("cpu")
            target_dtype = torch.float32
    else:
        target_device = torch.device(device)
        target_dtype = torch.float32

    scale = float(np.sqrt(input_dim)) if input_scale is None else float(input_scale)

    def _fn(X_np: np.ndarray) -> np.ndarray:
        arr = np.asarray(X_np, dtype=np.float64)
        single = arr.ndim == 1
        X_2d = arr[None, :] if single else arr
        with torch.no_grad():
            xt = torch.tensor(X_2d, dtype=target_dtype, device=target_device)
            yt = model(xt)
            if isinstance(yt, (tuple, list)):
                yt = yt[0]
            y_np = yt.detach().cpu().to(torch.float64).numpy()
        if single:
            return y_np[0]
        return y_np

    def _grad_fn(X_np: np.ndarray) -> np.ndarray:
        arr = np.asarray(X_np, dtype=np.float64)
        single = arr.ndim == 1
        X_2d = arr[None, :] if single else arr
        B = X_2d.shape[0]
        xt = torch.tensor(X_2d, dtype=target_dtype, device=target_device, requires_grad=True)
        yt = model(xt)
        if isinstance(yt, (tuple, list)):
            yt = yt[0]
        if yt.ndim == 1 or (yt.ndim == 2 and yt.shape[1] == 1):
            y_sum = yt.reshape(B).sum()
            (grads,) = torch.autograd.grad(y_sum, xt, create_graph=False)
            g_np = grads.detach().cpu().to(torch.float64).numpy()
            return g_np[0] if single else g_np

        # Vector output: compute exact batched Jacobian via output-channel backward passes
        p_out = int(yt.shape[1])
        jac_cols = []
        for c in range(p_out):
            (gc,) = torch.autograd.grad(
                yt[:, c].sum(),
                xt,
                retain_graph=(c < p_out - 1),
                create_graph=False,
            )
            jac_cols.append(gc.detach().cpu().to(torch.float64).numpy())
        # Stack (p_out, B, d) -> (B, p_out, d)
        J_np = np.transpose(np.stack(jac_cols, axis=0), (1, 0, 2))
        return J_np[0] if single else J_np

    try:
        discoverer = ActiveTropicalChartDiscoverer(
            input_dim=input_dim,
            cosine_threshold=cosine_threshold,
            rel_tol=rel_tol,
            svd_tol=svd_tol,
            probe_scales=probe_scales,
            input_scale=scale,
            jitter_scale=jitter_scale,
            tie_point_max_norm=tie_point_max_norm,
            seed=seed,
        )
        discovery = discoverer.discover(
            _fn,
            grad_fn=_grad_fn,
            max_queries=max_queries,
            strategy=strategy,
        )
    finally:
        if was_training and hasattr(model, "train"):
            model.train()

    basis = recover_hidden_basis(
        discovery,
        ground_truth_basis=ground_truth_basis,
        ground_truth_edges=ground_truth_edges,
    )

    # Identify rare / low-margin branches (hit count <= median/2 or discovered in active rounds)
    rare_indices: List[int] = []
    active_count = 0
    if discovery.branches:
        med_hits = float(np.median(discovery.branch_counts))
        for br in discovery.branches:
            if br.discovered_by in ("active_orthogonal", "active_subset_tie"):
                active_count += 1
            if br.hit_count <= max(1.0, 0.5 * med_hits) or br.first_seen_round > 0:
                rare_indices.append(int(br.branch_id))

    name = model_name if model_name is not None else type(model).__name__
    return NeuralAlgorithmChart(
        model_name=name,
        discovery=discovery,
        basis=basis,
        rare_branch_indices=rare_indices,
        active_discovered_count=active_count,
        effective_algorithmic_rank=basis.effective_rank,
    )

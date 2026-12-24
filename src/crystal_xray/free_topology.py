"""Free-Probability Antipodality & Multiscale Schur-Bott Topological Flux for Neural Geometry.

Brings two non-commutative operator-algebraic diagnostics into ``crystal-xray``:

1. **II_1-Factor Free-Probability Antipodality** (``free_probability_antipodality``):
   Given two Hermitian (or real symmetric) operators ``A, B`` of matching size ``N x N``
   (such as covariance matrices, token Grams, or weight Grams ``W^T W``), evaluates the
   stabilized tropical Fuglede-Kadison log-volume

   .. math::

       L(\\gamma; A, B) = \\frac{1}{2\\gamma N} \\operatorname{Tr} \\log\\bigl(e^{2\\gamma A} + e^{2\\gamma B}\\bigr)

   using an overflow-free shifted Householder-QR factorization (with an exact
   simultaneous-basis fast path for commuting pairs) and calibrates it against three exact
   spectrum-matched quantile benchmarks computed in ``O(N log N)`` time:

   - ``L_commuting``: co-monotone commuting alignment ``(1/N) sum_i max(a_i, b_i)``;
   - ``L_classical``: classical independence ``(1/N^2) sum_{i,j} max(a_i, b_j)`` via prefix sums;
   - ``L_free_antipodal``: Voiculescu counter-monotone II_1-factor limit
     ``(1/N) sum_i max(a_i, b_{N-1-i})``.

   On standard Gaussian spectra this separates classical ``1/sqrt(pi)`` from free
   ``sqrt(2/pi)`` (ratio ``sqrt(2)``); on standard Wigner semicircles ``[-2, 2]`` it
   separates classical ``256 / (45 pi^2)`` from free ``8 / (3 pi)`` (ratio ``15 pi / 32``).
   Using exact finite-``gamma`` benchmarks avoids both the ``ln(2)/(2*gamma)`` softplus bias
   on commuting pairs and the large-``gamma`` Cauchy-Binet minor snap on near-commuting
   matrices, while also exposing the ``1/gamma`` Richardson asymptotic limit ``L_asymptotic``.
   Paired with the dimension-normalized commutator ``c_comm``, it separates aligned commuting
   structure, commuting antipodal splitting, classical basis independence, and genuinely
   non-commuting II_1 freeness.

2. **Multiscale Schur-Bott Topological Flux** (``bott_flux_obstruction``):
   Given any 3-tuple of Hermitian coordinate or projected representation operators
   ``(X_1, X_2, X_3)``, constructs the Pauli-coupled Bott-Dirac spectral localizer
   ``H_BD = sigma_1 (x) X_1 + sigma_2 (x) X_2 + sigma_3 (x) X_3`` and measures its
   exact spectral index, spectral gap, smoothed topological asymmetry, Lichnerowicz
   commutator curvature ratio, Husimi-Bott two-projections localization cost
   ``Tr(Q_- P_+ Q_-)``, and multiscale off-center monopole flux.

3. **Transformer Residual-Stream & Weight-Gram Scan** (``layer_stream_free_topology_scan``):
   Scans a full layer-by-layer sequence of hidden states (plus optional attention-vs-MLP
   update blocks and weight-Gram pairs), combining ``Phi_free``, Log-Euclidean SPD
   Laplacian detail energy, Sra Stein divergence (via ``modular_filtration.alpoge_modular_xray``),
   Linear CKA, and chiral cross-layer Bott-Dirac curvature flux.

4. **Past-Future Weighted Amplitude Hankel Renyi-2 Bond Audit & Right-Polar CPTP Born-QMPS**
   (``past_future_renyi2_hankel_audit``, ``build_hankel_symbol_matrices``, ``fit_cptp_born_qmps``):
   Forms the square-root past-future amplitude Hankel matrix ``H_amp(u, v) = sqrt(P(u, v))``,
   computes its exact Renyi-2 entanglement entropy ``S_2 = -log(sum sigma_k^4 / (sum sigma_k^2)^2)``
   and model-free minimal bond-dimension lower bound ``d_min = exp(S_2) = PR(H_amp)``, and
   fits right-polar CPTP-normalized Born-QMPS Kraus operators
   ``K_a <- K_a (sum_b K_b^T K_b + eps I)^(-1/2)`` guaranteeing strict positivity and
   completeness ``sum_a K_a^T K_a = I`` (eliminating negative probability blowups of raw
   truncated Hankel WFAs).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .modular_filtration import alpoge_modular_xray

_PAULI_1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_PAULI_2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_PAULI_3 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


def _as_numpy_array(x: Any, *, complex_ok: bool = True) -> np.ndarray:
    """Convert NumPy array or optional PyTorch tensor to contiguous float64/complex128 ndarray."""
    if hasattr(x, "detach") and callable(x.detach):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    if complex_ok and np.iscomplexobj(arr):
        return np.ascontiguousarray(arr, dtype=np.complex128)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _hermitian_part(M: np.ndarray) -> np.ndarray:
    if np.iscomplexobj(M):
        return 0.5 * (M + M.conj().T)
    return 0.5 * (M + M.T)


def _classical_max_expectation(ea_sorted: np.ndarray, eb_sorted: np.ndarray) -> float:
    """Exact O(N log N) computation of (1/N^2) sum_{i,j} max(ea[i], eb[j]) via prefix sums."""
    n = ea_sorted.size
    if n == 0:
        return 0.0
    pref_b = np.empty(n + 1, dtype=np.float64)
    pref_b[0] = 0.0
    np.cumsum(eb_sorted, out=pref_b[1:])
    idx = np.searchsorted(eb_sorted, ea_sorted, side="right")
    total = np.sum(idx.astype(np.float64) * ea_sorted + (pref_b[n] - pref_b[idx]))
    return float(total / (float(n) * float(n)))


def _classical_logaddexp_expectation(
    ea_sorted: np.ndarray,
    eb_sorted: np.ndarray,
    gamma: float,
    L_classical_inf: float,
) -> float:
    """Exact finite-gamma classical benchmark (1/(2*gamma*N^2)) sum_{i,j} logaddexp(2g a_i, 2g b_j).

    Decomposes as ``L_classical_inf + (1/(2*gamma*N^2)) sum log1p(exp(-2*gamma*|a_i - b_j|))``
    and restricts the softplus correction to the exact active band ``|a_i - b_j| <= 18 / gamma``
    (outside which ``exp(-36) < 2.3e-16``).
    """
    n = ea_sorted.size
    if n == 0:
        return 0.0
    band = 18.0 / float(gamma)
    lo = np.searchsorted(eb_sorted, ea_sorted - band, side="left")
    hi = np.searchsorted(eb_sorted, ea_sorted + band, side="right")
    mean_width = float(np.mean(hi - lo))
    if n <= 1024 and mean_width > 0.25 * n:
        diff = np.abs(ea_sorted[:, None] - eb_sorted[None, :])
        corr = float(np.sum(np.log1p(np.exp(-2.0 * float(gamma) * diff))))
    else:
        corr = 0.0
        two_g = 2.0 * float(gamma)
        for i in range(n):
            li = int(lo[i])
            hi_i = int(hi[i])
            if hi_i > li:
                corr += float(np.sum(np.log1p(np.exp(-two_g * np.abs(ea_sorted[i] - eb_sorted[li:hi_i])))))
    return float(L_classical_inf + corr / (2.0 * float(gamma) * float(n) * float(n)))


def _bulk_median_scale(pos_eigs: np.ndarray) -> float:
    """Sink-immune bulk spectral scale: median of nontrivial positive eigenvalues."""
    max_e = float(pos_eigs[-1]) if pos_eigs.size else 0.0
    if max_e <= 1e-30:
        return 0.0
    nz = pos_eigs[pos_eigs > 1e-12 * max_e]
    if nz.size == 0:
        return max_e
    return float(np.median(nz))


def _prepare_operator(
    M: Any,
    *,
    normalize: str,
    log_spd_tau: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetrize and optionally normalize an N x N Hermitian matrix; return (H, eigvals, eigvecs)."""
    raw = _as_numpy_array(M, complex_ok=True)
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1] or raw.shape[0] < 2:
        raise ValueError(f"Expected square 2D Hermitian matrix (N >= 2), got shape {raw.shape}")
    if not np.all(np.isfinite(raw)):
        raise ValueError("Input operator contains NaN or Inf.")
    H = _hermitian_part(raw)
    eigvals, eigvecs = np.linalg.eigh(H)

    if normalize == "none":
        return H, eigvals, eigvecs

    if normalize == "zscore":
        mu = float(np.mean(eigvals))
        centered = eigvals - mu
        std = float(np.sqrt(np.mean(centered * centered)))
        new_eigs = centered / std if std > 1e-15 else centered
        H_out = (eigvecs * new_eigs) @ eigvecs.conj().T
        return _hermitian_part(H_out), new_eigs, eigvecs

    if normalize == "log_spd":
        if log_spd_tau <= 0.0:
            raise ValueError(f"log_spd_tau must be > 0, got {log_spd_tau}")
        pos = np.maximum(eigvals, 0.0)
        scale = _bulk_median_scale(pos)
        if scale <= 1e-30:
            shifted = eigvals - float(eigvals[0])
            scale = max(float(np.mean(shifted)), 1e-12)
            log_eigs = np.log(shifted / scale + float(log_spd_tau))
        else:
            log_eigs = np.log(pos / scale + float(log_spd_tau))
        mu = float(np.mean(log_eigs))
        centered = log_eigs - mu
        std = float(np.sqrt(np.mean(centered * centered)))
        new_eigs = centered / std if std > 1e-15 else centered
        H_out = (eigvecs * new_eigs) @ eigvecs.conj().T
        return _hermitian_part(H_out), new_eigs, eigvecs

    raise ValueError(f"Unknown normalize mode {normalize!r}; expected 'none', 'zscore', or 'log_spd'.")


def _normalized_commutator_from_ops(A: np.ndarray, B: np.ndarray, ea: np.ndarray, eb: np.ndarray) -> float:
    """Dimension-invariant normalized commutator: 0 for commuting, ~1 for freely independent."""
    n = A.shape[0]
    sig_a = float(np.sqrt(np.mean((ea - np.mean(ea)) ** 2)))
    sig_b = float(np.sqrt(np.mean((eb - np.mean(eb)) ** 2)))
    denom = np.sqrt(2.0) * sig_a * sig_b
    if denom <= 1e-30:
        return 0.0
    comm = A @ B - B @ A
    comm_rms = float(np.linalg.norm(comm, ord="fro")) / np.sqrt(float(n))
    return float(comm_rms / denom)


def _tropical_log_volume_at_gamma(
    ea: np.ndarray,
    eb: np.ndarray,
    W: np.ndarray,
    gamma: float,
    *,
    commuting_diag: Optional[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[float, bool]:
    """Compute L(gamma; A, B) = (1/(2*gamma*N)) Tr log(exp(2*gamma*A) + exp(2*gamma*B)).

    Uses exact simultaneous-basis log-sum-exp for commuting pairs and overflow-free shifted
    Householder QR for non-commuting pairs, returning ``(L_val, dynamic_range_saturated)``.
    """
    if gamma <= 0.0:
        raise ValueError(f"gamma must be strictly positive, got {gamma}")
    if commuting_diag is not None:
        da, db = commuting_diag
        val = float(np.mean(np.logaddexp(2.0 * gamma * da, 2.0 * gamma * db)) / (2.0 * gamma))
        return val, False

    c = float(max(ea[-1], eb[-1]))
    # Stacked matrix M = [diag(exp(gamma*(ea - c))) ; diag(exp(gamma*(eb - c))) @ W].
    # By Householder QR (M = Q R), prod |R_ii| = prod sigma_i(M) = sqrt(det(exp(2g(A-c)) + exp(2g(B-c)))),
    # matching SVD backward stability at ~3x lower cost with strictly <= 0 exponents (zero overflow).
    exp_a = np.exp(gamma * (ea - c))
    exp_b = np.exp(gamma * (eb - c))
    top = np.diag(exp_a.astype(W.dtype, copy=False))
    bot = exp_b[:, None] * W
    M = np.vstack([top, bot])
    R = np.linalg.qr(M, mode="r")
    rd = np.abs(np.diag(R))
    r_max = max(float(np.max(rd)), 1e-300)
    r_min = float(np.min(rd))
    saturated = bool(r_min <= 1e-15 * r_max)
    val = float(c + np.mean(np.log(np.maximum(rd, 1e-300))) / gamma)
    return val, saturated


@dataclass(frozen=True)
class FreeAntipodalityReport:
    """II_1-factor free-probability antipodality audit between two Hermitian operators."""

    phi_free: float                     # Clamped [0, 1] finite-gamma position: 0 commuting, ~0.68 classical, ->1 II_1 free
    phi_free_raw: float                 # Unclamped finite-gamma score at ref_gamma
    phi_excess_over_classical: float    # Finite-gamma excess over classical independence: <0 aligned, 0 class, >0 free
    regime: str                         # "COMMUTING_ALIGNED" | "CLASSICAL_INDEPENDENT" | "FREELY_NONCOMMUTING_II1"
    L_empirical: float                  # Exact tropical log-volume L(ref_gamma)
    L_asymptotic: float                 # 1/gamma Richardson limit estimate from top 2 unsaturated gammas
    L_by_gamma: Dict[float, float]      # Exact raw L(gamma) for every requested gamma
    phi_by_gamma: Dict[float, float]    # Exact finite-gamma calibrated phi_free(gamma) for every requested gamma
    L_commuting: float                  # Exact gamma->inf co-monotone floor: (1/N) sum max(a_i, b_i)
    L_classical: float                  # Exact gamma->inf classical benchmark: (1/N^2) sum_{i,j} max(a_i, b_j)
    L_free_antipodal: float             # Exact gamma->inf counter-monotone II_1 ceiling: (1/N) sum max(a_i, b_{N-1-i})
    spectrum_matched_ratio: float       # (L(ref) - L_comm(ref)) / (L_class(ref) - L_comm(ref)): 0 comm, 1 class, >1 free
    free_over_classical_ceiling: float  # (L_free - L_comm) / (L_classical - L_comm) (sqrt(2) Gauss, 15pi/32 Wigner)
    normalized_commutator: float        # Dimension-invariant commutator: 0 commuting, ~1 freely independent
    is_commuting_antipodal: bool        # True when commutator ~ 0 yet eigenvalues are anti-correlated
    ref_gamma: float                    # Reference inverse temperature used for primary phi_free and regime
    gammas: Tuple[float, ...]
    normalize: str
    dim: int
    dynamic_range_saturated: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "phi_free": float(self.phi_free),
            "phi_free_raw": float(self.phi_free_raw),
            "phi_excess_over_classical": float(self.phi_excess_over_classical),
            "regime": self.regime,
            "L_empirical": float(self.L_empirical),
            "L_asymptotic": float(self.L_asymptotic),
            "L_by_gamma": {str(k): float(v) for k, v in self.L_by_gamma.items()},
            "phi_by_gamma": {str(k): float(v) for k, v in self.phi_by_gamma.items()},
            "L_commuting": float(self.L_commuting),
            "L_classical": float(self.L_classical),
            "L_free_antipodal": float(self.L_free_antipodal),
            "spectrum_matched_ratio": float(self.spectrum_matched_ratio),
            "free_over_classical_ceiling": float(self.free_over_classical_ceiling),
            "normalized_commutator": float(self.normalized_commutator),
            "is_commuting_antipodal": bool(self.is_commuting_antipodal),
            "ref_gamma": float(self.ref_gamma),
            "gammas": [float(g) for g in self.gammas],
            "normalize": self.normalize,
            "dim": int(self.dim),
            "dynamic_range_saturated": bool(self.dynamic_range_saturated),
        }


def free_probability_antipodality(
    A: Any,
    B: Any,
    gammas: Sequence[float] = (2.0, 5.0, 10.0),
    *,
    normalize: str = "none",
    log_spd_tau: float = 1e-4,
    ref_gamma: Optional[float] = 5.0,
) -> FreeAntipodalityReport:
    """Measure II_1-factor free-probability antipodality Phi_free between Hermitian operators A and B.

    Parameters
    ----------
    A, B:
        Square ``(N, N)`` real symmetric or complex Hermitian matrices (NumPy arrays or
        PyTorch tensors).
    gammas:
        Positive inverse temperatures at which to evaluate the tropical Fuglede-Kadison
        log-volume ``L(gamma) = (1/(2*gamma*N)) Tr log(exp(2*gamma*A) + exp(2*gamma*B))``.
    normalize:
        - ``"none"`` (default): evaluate directly on ``A, B`` without rescaling (reproduces
          exact analytic Gaussian ``sqrt(2/pi)`` vs ``1/sqrt(pi)`` and Wigner ``8/(3*pi)``
          vs ``256/(45*pi^2)`` constants).
        - ``"zscore"``: shift each operator to zero trace mean and unit spectral standard deviation.
        - ``"log_spd"``: transform PSD covariance/Gram matrices to standardized Log-Euclidean
          tangent operators ``zscore(log(M / median_pos(M) + tau I))`` (scale-invariant and
          immune to extreme rank-1 attention sinks).
    log_spd_tau:
        Regularization ridge ``tau > 0`` used when ``normalize="log_spd"``.
    ref_gamma:
        Target inverse temperature used for the primary finite-``gamma`` ``phi_free``,
        ``phi_excess_over_classical``, and ``regime`` classification (default ``5.0``:
        calibrated against exact finite-``gamma`` commuting/classical/antipodal benchmarks,
        avoiding both large-``gamma`` float64 saturation on heavy-tailed spectra and the
        Cauchy-Binet tropical snap on near-commuting matrices). If ``ref_gamma`` is not in
        ``gammas`` or saturates, selects the closest unsaturated ``gamma <= ref_gamma``.
    """
    gamma_tuple = tuple(sorted(float(g) for g in gammas))
    if not gamma_tuple or any(g <= 0.0 or not np.isfinite(g) for g in gamma_tuple):
        raise ValueError(f"gammas must be a non-empty sequence of finite positive numbers, got {gammas}")

    Ha, ea, Va = _prepare_operator(A, normalize=normalize, log_spd_tau=log_spd_tau)
    Hb, eb, Vb = _prepare_operator(B, normalize=normalize, log_spd_tau=log_spd_tau)
    if Ha.shape != Hb.shape:
        raise ValueError(f"Operator shape mismatch: A has {Ha.shape}, B has {Hb.shape}")
    n = Ha.shape[0]

    # Exact gamma->inf spectrum-matched quantile benchmarks (all O(N log N))
    L_commuting = float(np.mean(np.maximum(ea, eb)))
    L_classical = _classical_max_expectation(ea, eb)
    L_free_antipodal = float(np.mean(np.maximum(ea, eb[::-1])))

    # Dimension-invariant commutator diagnostic
    c_comm = _normalized_commutator_from_ops(Ha, Hb, ea, eb)

    # Exact simultaneous-diagonalization fast path for commuting operators
    comm_frob = float(np.linalg.norm(Ha @ Hb - Hb @ Ha, ord="fro"))
    scale_ab = float(np.linalg.norm(Ha, ord="fro") * np.linalg.norm(Hb, ord="fro")) + 1e-30
    commuting_diag: Optional[Tuple[np.ndarray, np.ndarray]] = None
    if comm_frob <= 1e-11 * scale_ab:
        # Perturb with an irrational ratio so degenerate eigenspaces split simultaneously
        _, V_sim = np.linalg.eigh(_hermitian_part(Ha + 1.61803398875e-6 * Hb))
        da = np.real(np.sum(V_sim.conj() * (Ha @ V_sim), axis=0))
        db = np.real(np.sum(V_sim.conj() * (Hb @ V_sim), axis=0))
        commuting_diag = (da, db)
        W = np.empty((0, 0), dtype=np.float64)
    else:
        W = Vb.conj().T @ Va

    L_by_gamma: Dict[float, float] = {}
    phi_by_gamma: Dict[float, float] = {}
    bench_by_gamma: Dict[float, Tuple[float, float, float]] = {}
    safe_gammas: List[float] = []
    any_saturated = False

    eb_rev = eb[::-1]
    for g in gamma_tuple:
        lg, sat = _tropical_log_volume_at_gamma(ea, eb, W, g, commuting_diag=commuting_diag)
        lc_g = float(np.mean(np.logaddexp(2.0 * g * ea, 2.0 * g * eb)) / (2.0 * g))
        lf_g = float(np.mean(np.logaddexp(2.0 * g * ea, 2.0 * g * eb_rev)) / (2.0 * g))
        lcl_g = _classical_logaddexp_expectation(ea, eb, g, L_classical)

        L_by_gamma[g] = lg
        bench_by_gamma[g] = (lc_g, lcl_g, lf_g)
        span_g = lf_g - lc_g
        phi_by_gamma[g] = float(np.clip((lg - lc_g) / span_g, 0.0, 1.0)) if span_g > 1e-12 else 0.0

        if sat:
            any_saturated = True
        else:
            safe_gammas.append(g)

    # Choose reference gamma: prefer unsaturated ref_gamma (default 5.0), else nearest unsaturated <= ref_gamma
    pool = safe_gammas if safe_gammas else list(gamma_tuple)
    if ref_gamma is None:
        g_ref = pool[-1]
    else:
        rf = float(ref_gamma)
        le_pool = [g for g in pool if g <= rf + 1e-12]
        g_ref = le_pool[-1] if le_pool else pool[0]

    L_emp = L_by_gamma[g_ref]
    lc_ref, lcl_ref, lf_ref = bench_by_gamma[g_ref]

    # Asymptotic 1/gamma Richardson extrapolation from the top two unsaturated gammas
    if len(safe_gammas) >= 2:
        g1, g2 = safe_gammas[-2], safe_gammas[-1]
        L_extrap_raw = (g2 * L_by_gamma[g2] - g1 * L_by_gamma[g1]) / (g2 - g1)
        L_asymptotic = float(np.clip(L_extrap_raw, L_commuting, L_free_antipodal))
    else:
        L_asymptotic = float(np.clip(L_emp, L_commuting, L_free_antipodal))

    span_ref = lf_ref - lc_ref
    span_exc_ref = lf_ref - lcl_ref
    span_cls_ref = lcl_ref - lc_ref

    if span_ref <= 1e-12:
        phi_raw = 0.0
        phi_free = 0.0
    else:
        phi_raw = float((L_emp - lc_ref) / span_ref)
        phi_free = float(np.clip(phi_raw, 0.0, 1.0))

    if span_exc_ref <= 1e-12:
        phi_excess = 0.0
    else:
        phi_excess = float((L_emp - lcl_ref) / span_exc_ref)

    if span_cls_ref <= 1e-12:
        spec_ratio = 0.0
    else:
        spec_ratio = float((L_emp - lc_ref) / span_cls_ref)

    span_cls_inf = L_classical - L_commuting
    ceiling_ratio = (
        float((L_free_antipodal - L_commuting) / span_cls_inf)
        if span_cls_inf > 1e-12
        else 1.0
    )

    is_comm_anti = bool(c_comm < 0.05 and phi_excess > 0.25)

    # Regime classification using both finite-gamma antipodality and genuine non-commutativity
    class_phi_ref = span_cls_ref / max(span_ref, 1e-12) if span_ref > 1e-12 else 0.5
    if c_comm >= 0.15 and phi_excess > 0.30:
        regime = "FREELY_NONCOMMUTING_II1"
    elif phi_free < 0.65 * class_phi_ref or (c_comm < 0.10 and phi_excess < -0.50):
        regime = "COMMUTING_ALIGNED"
    else:
        regime = "CLASSICAL_INDEPENDENT"

    return FreeAntipodalityReport(
        phi_free=phi_free,
        phi_free_raw=phi_raw,
        phi_excess_over_classical=phi_excess,
        regime=regime,
        L_empirical=float(L_emp),
        L_asymptotic=float(L_asymptotic),
        L_by_gamma=L_by_gamma,
        phi_by_gamma=phi_by_gamma,
        L_commuting=L_commuting,
        L_classical=L_classical,
        L_free_antipodal=L_free_antipodal,
        spectrum_matched_ratio=spec_ratio,
        free_over_classical_ceiling=ceiling_ratio,
        normalized_commutator=c_comm,
        is_commuting_antipodal=is_comm_anti,
        ref_gamma=float(g_ref),
        gammas=gamma_tuple,
        normalize=normalize,
        dim=n,
        dynamic_range_saturated=any_saturated,
    )


def fuzzy_sphere_generators(dim: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return canonical spin-j SU(2) Hermitian generators (J_x, J_y, J_z) on C^dim (dim = 2j + 1)."""
    n = int(dim)
    if n < 2:
        raise ValueError(f"Fuzzy sphere dimension must be >= 2, got {n}")
    j = 0.5 * (n - 1)
    m = np.arange(j, -j - 0.5, -1.0, dtype=np.float64)
    Jz = np.diag(m).astype(np.complex128)
    Jp = np.zeros((n, n), dtype=np.complex128)
    idx = np.arange(n - 1)
    mk = m[idx + 1]
    Jp[idx, idx + 1] = np.sqrt(np.maximum(j * (j + 1.0) - mk * (mk + 1.0), 0.0))
    Jx = 0.5 * (Jp + Jp.conj().T)
    Jy = -0.5j * (Jp - Jp.conj().T)
    return Jx, Jy, Jz


@dataclass(frozen=True)
class BottFluxReport:
    """Multiscale Schur-Bott topological flux and commutator non-normality audit on a 3-tuple."""

    bott_index: float                    # Exact (1/2) Tr(sgn(H_BD)) integer invariant at origin
    smoothed_bott_flux: float            # Continuous (1/2) Tr(tanh(beta * H_BD)) spectral asymmetry
    spectral_gap: float                  # min |lambda(H_BD)| stability radius against commuting deformation
    lichnerowicz_curvature_ratio: float  # ||F_curv||_F / (||I_2 (x) R^2||_F + ||F_curv||_F) in [0, 1]
    commutator_non_normality: float      # Dimensionless pairwise commutator strength
    husimi_localization_cost: float      # Quantum variance sum in probe basis U: (1/n) sum (<R^2> - |<X>|^2)
    two_projections_trace: float         # Exact Tr(Q_- P_+ Q_-) Schur-Bott transport defect
    max_abs_multiscale_index: float      # Max |bott_index| across multiscale radial probe shifts
    multiscale_flux_energy: float        # RMS smoothed Bott flux across radial probe shifts
    regime: str                          # "FLAT_COMMUTING" | "NONCOMMUTING_CURVED" | "TOPOLOGICAL_BOTT_MONOPOLE"
    dim: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bott_index": float(self.bott_index),
            "smoothed_bott_flux": float(self.smoothed_bott_flux),
            "spectral_gap": float(self.spectral_gap),
            "lichnerowicz_curvature_ratio": float(self.lichnerowicz_curvature_ratio),
            "commutator_non_normality": float(self.commutator_non_normality),
            "husimi_localization_cost": float(self.husimi_localization_cost),
            "two_projections_trace": float(self.two_projections_trace),
            "max_abs_multiscale_index": float(self.max_abs_multiscale_index),
            "multiscale_flux_energy": float(self.multiscale_flux_energy),
            "regime": self.regime,
            "dim": int(self.dim),
        }


def _bott_dirac_matrix(X1: np.ndarray, X2: np.ndarray, X3: np.ndarray) -> np.ndarray:
    H = np.kron(_PAULI_1, X1) + np.kron(_PAULI_2, X2) + np.kron(_PAULI_3, X3)
    return 0.5 * (H + H.conj().T)


def bott_flux_obstruction(
    X1: Any,
    X2: Any,
    X3: Any,
    *,
    beta: float = 5.0,
    basis: Optional[Any] = None,
    multiscale_radii: Sequence[float] = (0.0, 0.35, 0.70),
    center: bool = True,
) -> BottFluxReport:
    """Measure commutator non-normality and multiscale Schur-Bott topological flux on (X1, X2, X3).

    Constructs the normalized Pauli-coupled Bott-Dirac spectral localizer
    ``H_BD = sigma_1 (x) x1 + sigma_2 (x) x2 + sigma_3 (x) x3`` whose square satisfies the
    Lichnerowicz curvature identity

    .. math::

        H_{\\mathrm{BD}}^2 = I_2 \\otimes (x_1^2 + x_2^2 + x_3^2)
        + i(\\sigma_1 \\otimes [x_2, x_3] + \\sigma_2 \\otimes [x_3, x_1] + \\sigma_3 \\otimes [x_1, x_2]).

    Any mutually commuting 3-tuple has zero Lichnerowicz curvature and identically zero
    Bott-Dirac index; a fuzzy sphere ``S^2_j`` has exact index ``+1`` (or ``-1``) and
    two-projections localization defect ``Tr(Q_- P_+ Q_-) >= 1`` growing as ``Theta(ln n)``.
    """
    ops = [_hermitian_part(_as_numpy_array(op, complex_ok=True)) for op in (X1, X2, X3)]
    n = ops[0].shape[0]
    for op in ops:
        if op.ndim != 2 or op.shape != (n, n) or n < 2:
            raise ValueError(f"Expected three matching square (N >= 2) Hermitian operators, got {op.shape}")
        if not np.all(np.isfinite(op)):
            raise ValueError("Operator contains NaN or Inf.")

    if center:
        eye_n = np.eye(n, dtype=np.complex128)
        ops = [op - (float(np.real(np.trace(op))) / float(n)) * eye_n for op in ops]

    R2_raw = ops[0] @ ops[0] + ops[1] @ ops[1] + ops[2] @ ops[2]
    rms_radius = float(np.sqrt(max(float(np.real(np.trace(R2_raw))) / float(n), 0.0)))
    if rms_radius <= 1e-30:
        return BottFluxReport(
            bott_index=0.0,
            smoothed_bott_flux=0.0,
            spectral_gap=0.0,
            lichnerowicz_curvature_ratio=0.0,
            commutator_non_normality=0.0,
            husimi_localization_cost=0.0,
            two_projections_trace=0.0,
            max_abs_multiscale_index=0.0,
            multiscale_flux_energy=0.0,
            regime="FLAT_COMMUTING",
            dim=n,
        )

    x1, x2, x3 = [op / rms_radius for op in ops]
    R2 = x1 @ x1 + x2 @ x2 + x3 @ x3

    # Exact Lichnerowicz curvature norm via Tr(sigma_a sigma_b) = 2 delta_ab
    c12 = float(np.linalg.norm(x1 @ x2 - x2 @ x1, ord="fro"))
    c23 = float(np.linalg.norm(x2 @ x3 - x3 @ x2, ord="fro"))
    c31 = float(np.linalg.norm(x3 @ x1 - x1 @ x3, ord="fro"))
    curv_frob = float(np.sqrt(2.0 * (c12 * c12 + c23 * c23 + c31 * c31)))
    r2_frob = float(np.sqrt(2.0) * np.linalg.norm(R2, ord="fro"))
    lich_ratio = float(curv_frob / (r2_frob + curv_frob + 1e-30))

    # Dimension-invariant pairwise commutator non-normality
    norms = [float(np.linalg.norm(x, ord="fro")) for x in (x1, x2, x3)]
    pair_scores: List[float] = []
    for c_ab, na, nb in ((c12, norms[0], norms[1]), (c23, norms[1], norms[2]), (c31, norms[2], norms[0])):
        denom = np.sqrt(2.0) * (na / np.sqrt(float(n))) * (nb / np.sqrt(float(n)))
        pair_scores.append((c_ab / np.sqrt(float(n))) / denom if denom > 1e-12 else 0.0)
    comm_non_norm = float(np.sqrt(np.mean(np.square(pair_scores))))

    # Origin Bott-Dirac Hamiltonian and exact spectral decomposition
    H0 = _bott_dirac_matrix(x1, x2, x3)
    ev0, vec0 = np.linalg.eigh(H0)
    tol = 1e-11
    bott_idx = float(0.5 * (int(np.sum(ev0 > tol)) - int(np.sum(ev0 < -tol))))
    gap = float(np.min(np.abs(ev0)))
    smooth_flux = float(0.5 * np.sum(np.tanh(float(beta) * ev0)))

    # Husimi-Bott localization cost and two-projections trace Tr(Q_- P_+ Q_-)
    if basis is not None:
        U = _as_numpy_array(basis, complex_ok=True)
        if U.shape != (n, n):
            raise ValueError(f"Expected orthonormal basis of shape ({n}, {n}), got {U.shape}")
    else:
        _, U = np.linalg.eigh(x3)

    # Spin centers s_i = (<u_i|x1|u_i>, <u_i|x2|u_i>, <u_i|x3|u_i>) in R^3
    sx = np.real(np.sum(U.conj() * (x1 @ U), axis=0))
    sy = np.real(np.sum(U.conj() * (x2 @ U), axis=0))
    sz = np.real(np.sum(U.conj() * (x3 @ U), axis=0))
    r2_diag = np.real(np.sum(U.conj() * (R2 @ U), axis=0))
    s_vec = np.stack([sx, sy, sz], axis=-1)  # (n, 3)
    s_norm_sq = np.sum(s_vec * s_vec, axis=-1)
    husimi_cost = float(np.mean(np.maximum(r2_diag - s_norm_sq, 0.0)))

    # Build Q_- = sum_i |-hat{s}_i><-hat{s}_i| (x) |u_i><u_i| via V_minus (2n, n)
    s_norms = np.sqrt(s_norm_sq)
    s_hat = np.zeros_like(s_vec)
    nonzero_s = s_norms > 1e-12
    s_hat[nonzero_s] = s_vec[nonzero_s] / s_norms[nonzero_s, None]
    s_hat[~nonzero_s] = np.array([0.0, 0.0, 1.0])
    chi = np.zeros((2, n), dtype=np.complex128)
    south = s_hat[:, 2] < -1.0 + 1e-12
    ns = ~south
    if np.any(ns):
        denom_ns = np.sqrt(2.0 * (1.0 + s_hat[ns, 2]))
        chi[0, ns] = -(s_hat[ns, 0] - 1.0j * s_hat[ns, 1]) / denom_ns
        chi[1, ns] = (1.0 + s_hat[ns, 2]) / denom_ns
    if np.any(south):
        chi[0, south] = 1.0
        chi[1, south] = 0.0

    V_minus = np.vstack([chi[0:1, :] * U, chi[1:2, :] * U])
    pos_mask = ev0 > tol
    if np.any(pos_mask):
        V_pos = vec0[:, pos_mask]
        proj = V_pos.conj().T @ V_minus
        two_proj_tr = float(np.sum(np.abs(proj) ** 2))
    else:
        two_proj_tr = 0.0

    # Multiscale radial probe scan (origin + 6 axis shifts per nonzero radius)
    max_abs_idx = abs(bott_idx)
    flux_samples = [smooth_flux]
    eye_n = np.eye(n, dtype=np.complex128)
    for r in multiscale_radii:
        rf = float(r)
        if rf <= 0.0:
            continue
        shifts = (
            (rf, 0.0, 0.0),
            (-rf, 0.0, 0.0),
            (0.0, rf, 0.0),
            (0.0, -rf, 0.0),
            (0.0, 0.0, rf),
            (0.0, 0.0, -rf),
        )
        for dx, dy, dz in shifts:
            Hr = _bott_dirac_matrix(x1 - dx * eye_n, x2 - dy * eye_n, x3 - dz * eye_n)
            evr = np.linalg.eigvalsh(Hr)
            idx_r = abs(0.5 * (int(np.sum(evr > tol)) - int(np.sum(evr < -tol))))
            if idx_r > max_abs_idx:
                max_abs_idx = float(idx_r)
            flux_samples.append(float(0.5 * np.sum(np.tanh(float(beta) * evr))))

    ms_flux_energy = float(np.sqrt(np.mean(np.square(flux_samples))))

    if (abs(bott_idx) >= 0.5 and gap > 1e-3) or (max_abs_idx >= 0.5 and abs(smooth_flux) >= 0.35):
        regime = "TOPOLOGICAL_BOTT_MONOPOLE"
    elif lich_ratio > 1e-3 or comm_non_norm > 1e-3:
        regime = "NONCOMMUTING_CURVED"
    else:
        regime = "FLAT_COMMUTING"

    return BottFluxReport(
        bott_index=bott_idx,
        smoothed_bott_flux=smooth_flux,
        spectral_gap=gap,
        lichnerowicz_curvature_ratio=lich_ratio,
        commutator_non_normality=comm_non_norm,
        husimi_localization_cost=husimi_cost,
        two_projections_trace=two_proj_tr,
        max_abs_multiscale_index=float(max_abs_idx),
        multiscale_flux_energy=ms_flux_energy,
        regime=regime,
        dim=n,
    )


def _flatten_hidden(H: Any, max_tokens: Optional[int]) -> np.ndarray:
    arr = _as_numpy_array(H, complex_ok=False)
    if arr.ndim == 3:
        arr = arr.reshape(-1, arr.shape[-1])
    elif arr.ndim != 2:
        raise ValueError(f"Expected 2D (N, D) or 3D (B, T, D) hidden states, got shape {arr.shape}")
    if max_tokens is not None and arr.shape[0] > max_tokens:
        idx = np.linspace(0, arr.shape[0] - 1, int(max_tokens), dtype=np.int64)
        arr = arr[idx]
    return arr


def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - np.mean(X, axis=0, keepdims=True)
    Yc = Y - np.mean(Y, axis=0, keepdims=True)
    n, dx = Xc.shape
    dy = Yc.shape[1]
    if max(dx, dy) <= n:
        cxy = Xc.T @ Yc
        cxx = Xc.T @ Xc
        cyy = Yc.T @ Yc
        num = float(np.sum(cxy * cxy))
        den = float(np.linalg.norm(cxx, ord="fro") * np.linalg.norm(cyy, ord="fro"))
    else:
        gx = Xc @ Xc.T
        gy = Yc @ Yc.T
        num = float(np.sum(gx * gy))
        den = float(np.linalg.norm(gx, ord="fro") * np.linalg.norm(gy, ord="fro"))
    if den <= 1e-30:
        return 0.0
    return float(np.clip(num / den, 0.0, 1.0))


def _spd_log_matrix(K: np.ndarray, tau: float) -> np.ndarray:
    Ks = _hermitian_part(K)
    ev, V = np.linalg.eigh(Ks)
    pos = np.maximum(ev, 0.0)
    scale = max(_bulk_median_scale(pos), 1e-30)
    log_ev = np.log(pos / scale + float(tau))
    L = (V * log_ev) @ V.T
    return 0.5 * (L + L.T)


@dataclass(frozen=True)
class LayerTransitionFreeReport:
    """Pairwise free-probability, Log-Euclidean SPD, Stein, CKA, and Bott-flux transition audit."""

    from_layer: str
    to_layer: str
    free_antipodality: FreeAntipodalityReport
    sra_stein_d_mod: float
    leak_next_ood: float
    miss_prev_core: float
    linear_cka: float
    log_euclidean_velocity: float
    bott_flux: BottFluxReport

    def to_dict(self) -> Dict[str, Any]:
        return {
            "from_layer": self.from_layer,
            "to_layer": self.to_layer,
            "free_antipodality": self.free_antipodality.to_dict(),
            "sra_stein_d_mod": float(self.sra_stein_d_mod),
            "leak_next_ood": float(self.leak_next_ood),
            "miss_prev_core": float(self.miss_prev_core),
            "linear_cka": float(self.linear_cka),
            "log_euclidean_velocity": float(self.log_euclidean_velocity),
            "bott_flux": self.bott_flux.to_dict(),
        }


@dataclass(frozen=True)
class LayerStreamFreeTopologyReport:
    """Full transformer residual-stream, block-update, and weight-Gram free-topology scan."""

    layer_names: Tuple[str, ...]
    transitions: Tuple[LayerTransitionFreeReport, ...]
    log_euclidean_laplacian_energy: Dict[str, float]
    attn_vs_mlp_free: Dict[str, FreeAntipodalityReport]
    weight_gram_free: Dict[str, FreeAntipodalityReport]
    mean_adjacent_phi_free: float
    max_adjacent_phi_free: float
    mean_adjacent_phi_excess: float
    mean_linear_cka: float
    mean_stein_d_mod: float
    mean_bott_curvature: float
    peak_laplacian_layer: Optional[str]
    dominant_transition_regime: str
    gram_mode: str
    normalize: str
    tau: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "layer_names": list(self.layer_names),
            "transitions": [t.to_dict() for t in self.transitions],
            "log_euclidean_laplacian_energy": {
                k: float(v) for k, v in self.log_euclidean_laplacian_energy.items()
            },
            "attn_vs_mlp_free": {k: v.to_dict() for k, v in self.attn_vs_mlp_free.items()},
            "weight_gram_free": {k: v.to_dict() for k, v in self.weight_gram_free.items()},
            "mean_adjacent_phi_free": float(self.mean_adjacent_phi_free),
            "max_adjacent_phi_free": float(self.max_adjacent_phi_free),
            "mean_adjacent_phi_excess": float(self.mean_adjacent_phi_excess),
            "mean_linear_cka": float(self.mean_linear_cka),
            "mean_stein_d_mod": float(self.mean_stein_d_mod),
            "mean_bott_curvature": float(self.mean_bott_curvature),
            "peak_laplacian_layer": self.peak_laplacian_layer,
            "dominant_transition_regime": self.dominant_transition_regime,
            "gram_mode": self.gram_mode,
            "normalize": self.normalize,
            "tau": float(self.tau),
        }


def _build_gram(H: np.ndarray, gram_mode: str) -> Tuple[np.ndarray, np.ndarray]:
    Hc = H - np.mean(H, axis=0, keepdims=True)
    n, d = Hc.shape
    if gram_mode == "token":
        K = (Hc @ Hc.T) / float(max(d, 1))
    elif gram_mode == "feature":
        K = (Hc.T @ Hc) / float(max(n, 1))
    else:
        raise ValueError(f"Unknown gram_mode {gram_mode!r}; expected 'token' or 'feature'.")
    return 0.5 * (K + K.T), Hc


def layer_stream_free_topology_scan(
    hidden_states_by_layer: Union[Mapping[str, Any], Sequence[Any]],
    weight_grams: Optional[Mapping[str, Tuple[Any, Any]]] = None,
    *,
    attn_updates_by_layer: Optional[Union[Mapping[str, Any], Sequence[Any]]] = None,
    mlp_updates_by_layer: Optional[Union[Mapping[str, Any], Sequence[Any]]] = None,
    gammas: Sequence[float] = (2.0, 5.0, 10.0),
    ref_gamma: Optional[float] = 5.0,
    tau: float = 1e-4,
    normalize: str = "log_spd",
    max_tokens: Optional[int] = 256,
    gram_mode: str = "token",
    bott_multiscale_radii: Sequence[float] = (0.0, 0.35),
) -> LayerStreamFreeTopologyReport:
    """Scan a transformer residual stream (and optional attn/MLP blocks and weight Grams).

    Parameters
    ----------
    hidden_states_by_layer:
        Sequence ``[H_0, H_1, ..., H_L]`` or ordered mapping ``{layer_name: H_l}``, where
        each ``H_l`` has shape ``(N, D)`` or ``(B, T, D)``.
    weight_grams:
        Optional mapping ``{pair_name: (Gram_A, Gram_B)}`` of square Hermitian weight-Gram
        matrices (e.g., ``(W_Q^T W_Q, W_K^T W_K)`` or ``(W_up^T W_up, W_gate^T W_gate)``).
    attn_updates_by_layer, mlp_updates_by_layer:
        Optional per-layer attention and MLP update tensors to measure block-update freeness
        ``Phi_free(K_l^attn, K_l^mlp)``.
    gammas:
        Inverse temperatures passed to ``free_probability_antipodality``.
    ref_gamma:
        Primary reference temperature for finite-``gamma`` scoring (default ``5.0``).
    tau:
        Log-SPD and Sra Stein regularization ridge (default ``1e-4``).
    normalize:
        Operator normalization for ``free_probability_antipodality`` (default ``"log_spd"``
        for scale-invariant, attention-sink-resistant comparison across layers).
    max_tokens:
        Deterministic token subsample ceiling (default ``256``) when ``gram_mode="token"``.
    gram_mode:
        ``"token"`` (``N x N`` sample Gram, works even when ``D_l != D_{l+1}`` and stays
        full-rank for ``N <= D``) or ``"feature"`` (``D x D`` feature covariance).
    """
    if isinstance(hidden_states_by_layer, Mapping):
        names = tuple(str(k) for k in hidden_states_by_layer.keys())
        raw_layers = [hidden_states_by_layer[k] for k in hidden_states_by_layer.keys()]
    else:
        raw_layers = list(hidden_states_by_layer)
        names = tuple(f"layer_{i}" for i in range(len(raw_layers)))

    if len(raw_layers) < 2:
        raise ValueError(f"Need at least 2 layers to scan transitions, got {len(raw_layers)}")

    hiddens = [_flatten_hidden(h, max_tokens if gram_mode == "token" else None) for h in raw_layers]
    n0 = hiddens[0].shape[0]
    for idx, h in enumerate(hiddens):
        if h.shape[0] != n0:
            raise ValueError(f"Sample/token count mismatch at {names[idx]}: {h.shape[0]} vs {n0}")

    grams: List[np.ndarray] = []
    centered_h: List[np.ndarray] = []
    log_spds: List[np.ndarray] = []
    for h in hiddens:
        K, Hc = _build_gram(h, gram_mode)
        grams.append(K)
        centered_h.append(Hc)
        log_spds.append(_spd_log_matrix(K, tau=tau))

    # Second-order Log-Euclidean SPD Laplacian detail energy at every interior layer
    lap_energy: Dict[str, float] = {}
    dim_op = log_spds[0].shape[0]
    for i in range(1, len(log_spds) - 1):
        midpoint = 0.5 * (log_spds[i - 1] + log_spds[i + 1])
        diff = log_spds[i] - midpoint
        lap_energy[names[i]] = float(np.sum(diff * diff) / float(dim_op))

    transitions: List[LayerTransitionFreeReport] = []
    for i in range(len(hiddens) - 1):
        fa = free_probability_antipodality(
            grams[i],
            grams[i + 1],
            gammas=gammas,
            normalize=normalize,
            log_spd_tau=tau,
            ref_gamma=ref_gamma,
        )
        stein = alpoge_modular_xray(hiddens[i], hiddens[i + 1], tau=tau)
        cka = _linear_cka(hiddens[i], hiddens[i + 1])
        le_diff = log_spds[i + 1] - log_spds[i]
        le_vel = float(np.linalg.norm(le_diff, ord="fro") / np.sqrt(float(dim_op)))

        # Build canonical Hermitian chiral triple (X1, X2_chiral, X3) on the shared operator space:
        # X1 = centered z-scored Log-SPD(K_i), X3 = centered z-scored Log-SPD(K_{i+1}),
        # X2 = i * skew-symmetric cross-layer transport curl (zero iff layer evolution is reversible/symmetric).
        x1_op = log_spds[i] - (float(np.trace(log_spds[i])) / float(dim_op)) * np.eye(dim_op)
        x3_op = log_spds[i + 1] - (float(np.trace(log_spds[i + 1])) / float(dim_op)) * np.eye(dim_op)
        s1 = max(float(np.linalg.norm(x1_op, ord="fro")) / np.sqrt(float(dim_op)), 1e-12)
        s3 = max(float(np.linalg.norm(x3_op, ord="fro")) / np.sqrt(float(dim_op)), 1e-12)
        x1_op = x1_op / s1
        x3_op = x3_op / s3

        if centered_h[i].shape == centered_h[i + 1].shape:
            if gram_mode == "token":
                T_cross = centered_h[i] @ centered_h[i + 1].T
            else:
                T_cross = centered_h[i].T @ centered_h[i + 1]
            t_rms = max(float(np.linalg.norm(T_cross, ord="fro")) / np.sqrt(float(dim_op)), 1e-12)
            skew = 0.5 * (T_cross - T_cross.T) / t_rms
            x2_chiral = 1.0j * skew
        else:
            comm_13 = x1_op @ x3_op - x3_op @ x1_op
            x2_chiral = 0.5j * comm_13

        bf = bott_flux_obstruction(
            x1_op,
            x2_chiral,
            x3_op,
            multiscale_radii=bott_multiscale_radii,
            center=False,
        )
        transitions.append(
            LayerTransitionFreeReport(
                from_layer=names[i],
                to_layer=names[i + 1],
                free_antipodality=fa,
                sra_stein_d_mod=float(stein.d_mod),
                leak_next_ood=float(stein.leak_student_ood),
                miss_prev_core=float(stein.miss_teacher_core),
                linear_cka=cka,
                log_euclidean_velocity=le_vel,
                bott_flux=bf,
            )
        )

    # Optional attention-vs-MLP update block freeness
    attn_mlp_out: Dict[str, FreeAntipodalityReport] = {}
    if attn_updates_by_layer is not None and mlp_updates_by_layer is not None:
        if isinstance(attn_updates_by_layer, Mapping) and isinstance(mlp_updates_by_layer, Mapping):
            common_keys = [k for k in attn_updates_by_layer.keys() if k in mlp_updates_by_layer]
            pairs_am = [(str(k), attn_updates_by_layer[k], mlp_updates_by_layer[k]) for k in common_keys]
        else:
            alist = list(attn_updates_by_layer)
            mlist = list(mlp_updates_by_layer)
            if len(alist) != len(mlist):
                raise ValueError("attn_updates_by_layer and mlp_updates_by_layer must have matching length.")
            pairs_am = [(f"block_{idx}", a, m) for idx, (a, m) in enumerate(zip(alist, mlist))]
        for label, a_upd, m_upd in pairs_am:
            ha = _flatten_hidden(a_upd, max_tokens if gram_mode == "token" else None)
            hm = _flatten_hidden(m_upd, max_tokens if gram_mode == "token" else None)
            ka, _ = _build_gram(ha, gram_mode)
            km, _ = _build_gram(hm, gram_mode)
            attn_mlp_out[label] = free_probability_antipodality(
                ka, km, gammas=gammas, normalize=normalize, log_spd_tau=tau, ref_gamma=ref_gamma
            )

    # Optional weight-Gram pair freeness
    weight_out: Dict[str, FreeAntipodalityReport] = {}
    if weight_grams is not None:
        for label, (ga, gb) in weight_grams.items():
            weight_out[str(label)] = free_probability_antipodality(
                ga, gb, gammas=gammas, normalize=normalize, log_spd_tau=tau, ref_gamma=ref_gamma
            )

    phis = [t.free_antipodality.phi_free for t in transitions]
    excs = [t.free_antipodality.phi_excess_over_classical for t in transitions]
    ckas = [t.linear_cka for t in transitions]
    steins = [t.sra_stein_d_mod for t in transitions]
    curvs = [t.bott_flux.lichnerowicz_curvature_ratio for t in transitions]

    reg_counts: Dict[str, int] = {}
    for t in transitions:
        reg_counts[t.free_antipodality.regime] = reg_counts.get(t.free_antipodality.regime, 0) + 1
    dom_regime = max(reg_counts.items(), key=lambda kv: kv[1])[0]
    peak_lap = max(lap_energy.items(), key=lambda kv: kv[1])[0] if lap_energy else None

    return LayerStreamFreeTopologyReport(
        layer_names=names,
        transitions=tuple(transitions),
        log_euclidean_laplacian_energy=lap_energy,
        attn_vs_mlp_free=attn_mlp_out,
        weight_gram_free=weight_out,
        mean_adjacent_phi_free=float(np.mean(phis)),
        max_adjacent_phi_free=float(np.max(phis)),
        mean_adjacent_phi_excess=float(np.mean(excs)),
        mean_linear_cka=float(np.mean(ckas)),
        mean_stein_d_mod=float(np.mean(steins)),
        mean_bott_curvature=float(np.mean(curvs)),
        peak_laplacian_layer=peak_lap,
        dominant_transition_regime=dom_regime,
        gram_mode=gram_mode,
        normalize=normalize,
        tau=float(tau),
    )


# =============================================================================
# 4. Past-Future Amplitude Hankel Renyi-2 Bond Audit & Right-Polar CPTP Born-QMPS
# =============================================================================


@dataclass(frozen=True)
class PastFutureHankelReport:
    """Model-free past-future amplitude Hankel Renyi-2 entanglement & bond-dimension lower bound."""

    renyi2_entropy: float
    von_neumann_entropy: float
    d_min_bond_dim: float
    participation_ratio: float
    effective_vn_bond_dim: float
    numerical_rank: int
    purity: float
    singular_values: Tuple[float, ...]
    shape: Tuple[int, int]
    n_observations: int
    past_len: Optional[int]
    future_len: Optional[int]
    regime: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "renyi2_entropy": float(self.renyi2_entropy),
            "von_neumann_entropy": float(self.von_neumann_entropy),
            "d_min_bond_dim": float(self.d_min_bond_dim),
            "participation_ratio": float(self.participation_ratio),
            "effective_vn_bond_dim": float(self.effective_vn_bond_dim),
            "numerical_rank": int(self.numerical_rank),
            "purity": float(self.purity),
            "singular_values": [float(s) for s in self.singular_values],
            "shape": [int(self.shape[0]), int(self.shape[1])],
            "n_observations": int(self.n_observations),
            "past_len": None if self.past_len is None else int(self.past_len),
            "future_len": None if self.future_len is None else int(self.future_len),
            "regime": self.regime,
        }


def _normalize_sequence_batch(data: Any) -> Tuple[List[Any], bool]:
    """Normalize a 1D sequence or batch of 1D sequences; report whether all entries are integer arrays."""
    if hasattr(data, "detach") and callable(data.detach):
        arr = data.detach().cpu().numpy()
        if arr.ndim == 1:
            return [arr], np.issubdtype(arr.dtype, np.integer)
        if arr.ndim == 2:
            return [arr[i] for i in range(arr.shape[0])], np.issubdtype(arr.dtype, np.integer)
        raise ValueError(f"Expected 1D or 2D token tensor, got ndim={arr.ndim}")

    if isinstance(data, np.ndarray):
        if data.ndim == 1:
            return [data], np.issubdtype(data.dtype, np.integer)
        if data.ndim == 2:
            return [data[i] for i in range(data.shape[0])], np.issubdtype(data.dtype, np.integer)
        raise ValueError(f"Expected 1D or 2D ndarray, got ndim={data.ndim}")

    if isinstance(data, (str, bytes)):
        return [list(data)], False

    if isinstance(data, Sequence):
        items = list(data)
        if not items:
            raise ValueError("Sequence input must be non-empty.")
        first = items[0]
        if isinstance(first, (list, tuple, np.ndarray, str, bytes)) or (
            hasattr(first, "detach") and callable(first.detach)
        ):
            seqs: List[Any] = []
            all_int = True
            for item in items:
                if hasattr(item, "detach") and callable(item.detach):
                    a = item.detach().cpu().numpy()
                    seqs.append(a)
                    all_int = all_int and np.issubdtype(a.dtype, np.integer)
                elif isinstance(item, np.ndarray):
                    seqs.append(item)
                    all_int = all_int and np.issubdtype(item.dtype, np.integer)
                elif isinstance(item, (str, bytes)):
                    seqs.append(list(item))
                    all_int = False
                else:
                    lst = list(item)
                    seqs.append(lst)
                    all_int = all_int and all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in lst)
            if all_int:
                seqs = [np.asarray(s, dtype=np.int64) for s in seqs]
            return seqs, all_int

        is_int = all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in items)
        if is_int:
            return [np.asarray(items, dtype=np.int64)], True
        return [items], False

    raise ValueError(f"Unsupported input type {type(data)!r} for past-future Hankel construction.")


def _joint_counts_from_sequences(
    sequences: List[Any],
    all_int: bool,
    past_len: int,
    future_len: int,
) -> Tuple[np.ndarray, int]:
    """Build empirical joint past-future count matrix C(u, v) from discrete token sequences."""
    if past_len < 1 or future_len < 1:
        raise ValueError(f"past_len and future_len must be >= 1, got ({past_len}, {future_len})")
    win = past_len + future_len

    # Fast vectorized integer path via sliding_window_view + exact radix encoding
    if all_int:
        valid_seqs = [np.asarray(s, dtype=np.int64).ravel() for s in sequences if len(s) >= win]
        if not valid_seqs:
            raise ValueError(f"No sequence has length >= past_len + future_len ({win}).")
        all_tokens = np.concatenate(valid_seqs)
        min_tok = int(np.min(all_tokens))
        max_tok = int(np.max(all_tokens))
        span = max_tok - min_tok + 1
        max_k = max(past_len, future_len)
        if span >= 1 and (span == 1 or max_k * np.log2(float(span)) < 61.0):
            base = int(span)
            p_powers = (base ** np.arange(past_len - 1, -1, -1, dtype=np.int64))
            f_powers = (base ** np.arange(future_len - 1, -1, -1, dtype=np.int64))
            p_codes_list: List[np.ndarray] = []
            f_codes_list: List[np.ndarray] = []
            for seq in valid_seqs:
                shifted = seq - min_tok
                windows = np.lib.stride_tricks.sliding_window_view(shifted, win)
                p_codes_list.append(windows[:, :past_len] @ p_powers)
                f_codes_list.append(windows[:, past_len:] @ f_powers)
            p_codes = np.concatenate(p_codes_list)
            f_codes = np.concatenate(f_codes_list)
            _, p_inv = np.unique(p_codes, return_inverse=True)
            _, f_inv = np.unique(f_codes, return_inverse=True)
            n_p = int(np.max(p_inv)) + 1
            n_f = int(np.max(f_inv)) + 1
            flat_idx = p_inv * n_f + f_inv
            counts = np.bincount(flat_idx, minlength=n_p * n_f).reshape(n_p, n_f).astype(np.float64)
            return counts, int(p_codes.size)

    # General hashable fallback (strings, tuples, large vocabularies)
    past_map: Dict[Tuple[Any, ...], int] = {}
    fut_map: Dict[Tuple[Any, ...], int] = {}
    pair_counts: Dict[Tuple[int, int], int] = {}
    n_obs = 0
    for seq in sequences:
        seq_list = seq.tolist() if isinstance(seq, np.ndarray) else list(seq)
        t_len = len(seq_list)
        if t_len < win:
            continue
        for t in range(t_len - win + 1):
            u = tuple(seq_list[t : t + past_len])
            v = tuple(seq_list[t + past_len : t + win])
            ui = past_map.get(u)
            if ui is None:
                ui = len(past_map)
                past_map[u] = ui
            vi = fut_map.get(v)
            if vi is None:
                vi = len(fut_map)
                fut_map[v] = vi
            key = (ui, vi)
            pair_counts[key] = pair_counts.get(key, 0) + 1
            n_obs += 1
    if n_obs == 0:
        raise ValueError(f"No sequence has length >= past_len + future_len ({win}).")
    counts = np.zeros((len(past_map), len(fut_map)), dtype=np.float64)
    for (ui, vi), cnt in pair_counts.items():
        counts[ui, vi] = float(cnt)
    return counts, n_obs


def past_future_renyi2_hankel_audit(
    joint_probs_or_sequences: Any,
    *,
    past_len: int = 2,
    future_len: int = 2,
    rank_tol: float = 1e-10,
    is_joint_matrix: Optional[bool] = None,
) -> PastFutureHankelReport:
    """Compute the past-future weighted amplitude Hankel Renyi-2 bond-dimension lower bound.

    Accepts either:
      - a 2D nonnegative array of joint past-future probabilities (or counts) ``P(u, v)``; or
      - a 1D sequence (or batch of 1D sequences) of discrete symbols, from which the empirical
        joint distribution ``P(u, v)`` over length-``past_len`` pasts and length-``future_len``
        futures is estimated automatically.

    Constructs the normalized weighted amplitude Hankel matrix

    .. math::

        H_{\\mathrm{amp}}(u, v) = \\sqrt{p(u) P(v \\mid u)} = \\sqrt{P(u, v)},
        \\qquad \\|H_{\\mathrm{amp}}\\|_F = 1,

    and returns the exact Renyi-2 entanglement entropy

    .. math::

        S_2(\\rho) = -\\log\\frac{\\sum_k \\sigma_k^4}{\\bigl(\\sum_k \\sigma_k^2\\bigr)^2}
        = \\log\\operatorname{PR}(H_{\\mathrm{amp}}),

    its exact minimal state/KV bond-dimension lower bound ``d_min = exp(S_2) = PR(H_amp)``,
    von Neumann entanglement entropy ``S_1``, and numerical rank.
    """
    treat_as_matrix = is_joint_matrix
    if treat_as_matrix is None:
        if hasattr(joint_probs_or_sequences, "detach") and callable(joint_probs_or_sequences.detach):
            probe_arr = joint_probs_or_sequences.detach().cpu().numpy()
            treat_as_matrix = bool(probe_arr.ndim == 2 and np.issubdtype(probe_arr.dtype, np.floating))
        elif isinstance(joint_probs_or_sequences, np.ndarray):
            treat_as_matrix = bool(
                joint_probs_or_sequences.ndim == 2
                and np.issubdtype(joint_probs_or_sequences.dtype, np.floating)
            )
        else:
            treat_as_matrix = False

    if treat_as_matrix:
        P_raw = _as_numpy_array(joint_probs_or_sequences, complex_ok=False)
        if P_raw.ndim != 2 or P_raw.shape[0] < 1 or P_raw.shape[1] < 1:
            raise ValueError(f"Expected non-empty 2D joint probability matrix, got shape {P_raw.shape}")
        if not np.all(np.isfinite(P_raw)):
            raise ValueError("Joint probability matrix contains NaN or Inf.")
        if float(np.min(P_raw)) < -1e-12:
            raise ValueError(f"Joint probabilities must be nonnegative, got min={float(np.min(P_raw)):.3e}")
        P_clean = np.maximum(P_raw, 0.0)
        total = float(np.sum(P_clean))
        if total <= 0.0:
            raise ValueError("Joint probability matrix has zero total mass.")
        P_joint = P_clean / total
        n_obs = int(round(total)) if abs(total - round(total)) < 1e-6 and total > 1.5 else int(P_joint.size)
        used_past_len: Optional[int] = None
        used_future_len: Optional[int] = None
    else:
        seqs, all_int = _normalize_sequence_batch(joint_probs_or_sequences)
        counts, n_obs = _joint_counts_from_sequences(seqs, all_int, int(past_len), int(future_len))
        P_joint = counts / float(np.sum(counts))
        used_past_len = int(past_len)
        used_future_len = int(future_len)

    H_amp = np.sqrt(np.maximum(P_joint, 0.0))
    sv = np.linalg.svd(H_amp, compute_uv=False)
    sv2 = sv * sv
    sum_sv2 = float(np.sum(sv2))
    if sum_sv2 <= 1e-30:
        raise ValueError("Amplitude Hankel matrix has zero Frobenius norm.")

    lam = sv2 / sum_sv2
    purity = float(np.sum(lam * lam))
    d_min = float(1.0 / max(purity, 1e-300))
    renyi2 = float(max(0.0, -np.log(max(purity, 1e-300))))

    pos_lam = lam[lam > 1e-300]
    vn_ent = float(max(0.0, -np.sum(pos_lam * np.log(pos_lam))))
    eff_vn_dim = float(np.exp(vn_ent))

    sv_max = float(sv[0]) if sv.size > 0 else 0.0
    num_rank = int(np.sum(sv > float(rank_tol) * sv_max)) if sv_max > 0.0 else 0
    min_side = min(int(H_amp.shape[0]), int(H_amp.shape[1]))

    if d_min <= 1.0 + 1e-6:
        regime = "MEMORYLESS_IID"
    elif num_rank <= max(2, min_side // 2) and d_min <= 0.65 * float(min_side):
        regime = "LOW_RANK_MARKOVIAN"
    else:
        regime = "HIGH_ENTANGLEMENT_NONMARKOVIAN"

    return PastFutureHankelReport(
        renyi2_entropy=renyi2,
        von_neumann_entropy=vn_ent,
        d_min_bond_dim=d_min,
        participation_ratio=d_min,
        effective_vn_bond_dim=eff_vn_dim,
        numerical_rank=num_rank,
        purity=purity,
        singular_values=tuple(float(s) for s in sv),
        shape=(int(H_amp.shape[0]), int(H_amp.shape[1])),
        n_observations=int(n_obs),
        past_len=used_past_len,
        future_len=used_future_len,
        regime=regime,
    )


def build_hankel_symbol_matrices(
    sequences: Any,
    *,
    past_len: int = 2,
    future_len: int = 2,
    amplitude: bool = False,
) -> Tuple[np.ndarray, Dict[Any, np.ndarray]]:
    """Build aligned 0-step ``H(u, v) = P(u, v)`` and 1-step ``H_a(u, v) = P(u, a, v)`` Hankels."""
    if past_len < 1 or future_len < 1:
        raise ValueError(f"past_len and future_len must be >= 1, got ({past_len}, {future_len})")
    seqs, all_int = _normalize_sequence_batch(sequences)
    win0 = past_len + future_len
    win1 = past_len + 1 + future_len

    if all_int:
        valid_seqs = [np.asarray(s, dtype=np.int64).ravel() for s in seqs if len(s) >= win1]
        if not valid_seqs:
            raise ValueError(f"No sequence has length >= past_len + 1 + future_len ({win1}).")
        all_tok = np.concatenate(valid_seqs)
        min_tok = int(np.min(all_tok))
        max_tok = int(np.max(all_tok))
        span = max_tok - min_tok + 1
        max_k = max(past_len, future_len)
        if span >= 1 and (span == 1 or max_k * np.log2(float(span)) < 61.0):
            base = int(span)
            p_pow = base ** np.arange(past_len - 1, -1, -1, dtype=np.int64)
            f_pow = base ** np.arange(future_len - 1, -1, -1, dtype=np.int64)
            p1_list: List[np.ndarray] = []
            a1_list: List[np.ndarray] = []
            f1_list: List[np.ndarray] = []
            p0_list: List[np.ndarray] = []
            f0_list: List[np.ndarray] = []
            for seq in valid_seqs:
                sh = seq - min_tok
                w1 = np.lib.stride_tricks.sliding_window_view(sh, win1)
                p1_list.append(w1[:, :past_len] @ p_pow)
                a1_list.append(w1[:, past_len] + min_tok)
                f1_list.append(w1[:, past_len + 1 :] @ f_pow)
                w0 = np.lib.stride_tricks.sliding_window_view(sh, win0)
                p0_list.append(w0[:, :past_len] @ p_pow)
                f0_list.append(w0[:, past_len:] @ f_pow)
            p1_all = np.concatenate(p1_list)
            a1_all = np.concatenate(a1_list)
            f1_all = np.concatenate(f1_list)
            p0_all = np.concatenate(p0_list)
            f0_all = np.concatenate(f0_list)

            # Unified past/future codebooks across 0-step and 1-step windows
            p_vocab = np.unique(np.concatenate([p0_all, p1_all]))
            f_vocab = np.unique(np.concatenate([f0_all, f1_all]))
            uniq_a, a_inv = np.unique(a1_all, return_inverse=True)

            p0_inv = np.searchsorted(p_vocab, p0_all)
            f0_inv = np.searchsorted(f_vocab, f0_all)
            p1_inv = np.searchsorted(p_vocab, p1_all)
            f1_inv = np.searchsorted(f_vocab, f1_all)

            n_p = int(p_vocab.size)
            n_f = int(f_vocab.size)
            n_a = int(uniq_a.size)

            H0 = np.bincount(p0_inv * n_f + f0_inv, minlength=n_p * n_f).reshape(n_p, n_f).astype(np.float64)
            H0 /= float(p0_all.size)

            flat_3d = (a_inv * n_p + p1_inv) * n_f + f1_inv
            tensor = np.bincount(flat_3d, minlength=n_a * n_p * n_f).reshape(n_a, n_p, n_f).astype(np.float64)
            tensor /= float(p1_all.size)

            if amplitude:
                H_base = np.sqrt(np.maximum(H0, 0.0))
                H_syms = {int(sym): np.sqrt(np.maximum(tensor[idx], 0.0)) for idx, sym in enumerate(uniq_a)}
            else:
                H_base = H0
                H_syms = {int(sym): tensor[idx] for idx, sym in enumerate(uniq_a)}
            return H_base, H_syms

    past_map: Dict[Tuple[Any, ...], int] = {}
    fut_map: Dict[Tuple[Any, ...], int] = {}
    sym_map: Dict[Any, int] = {}
    pairs0: Dict[Tuple[int, int], int] = {}
    triples1: Dict[Tuple[int, int, int], int] = {}
    n_obs0 = 0
    n_obs1 = 0
    for seq in seqs:
        sl = seq.tolist() if isinstance(seq, np.ndarray) else list(seq)
        if len(sl) < win1:
            continue
        for t in range(len(sl) - win0 + 1):
            u0 = tuple(sl[t : t + past_len])
            v0 = tuple(sl[t + past_len : t + win0])
            ui0 = past_map.setdefault(u0, len(past_map))
            vi0 = fut_map.setdefault(v0, len(fut_map))
            pairs0[(ui0, vi0)] = pairs0.get((ui0, vi0), 0) + 1
            n_obs0 += 1
        for t in range(len(sl) - win1 + 1):
            u = tuple(sl[t : t + past_len])
            a = sl[t + past_len]
            v = tuple(sl[t + past_len + 1 : t + win1])
            ui = past_map.setdefault(u, len(past_map))
            ai = sym_map.setdefault(a, len(sym_map))
            vi = fut_map.setdefault(v, len(fut_map))
            triples1[(ai, ui, vi)] = triples1.get((ai, ui, vi), 0) + 1
            n_obs1 += 1
    if n_obs1 == 0:
        raise ValueError(f"No sequence has length >= past_len + 1 + future_len ({win1}).")
    inv_sym = [None] * len(sym_map)
    for k_s, idx_s in sym_map.items():
        inv_sym[idx_s] = k_s
    H0_g = np.zeros((len(past_map), len(fut_map)), dtype=np.float64)
    for (ui, vi), cnt in pairs0.items():
        H0_g[ui, vi] = float(cnt) / float(n_obs0)
    tensor_g = np.zeros((len(sym_map), len(past_map), len(fut_map)), dtype=np.float64)
    for (ai, ui, vi), cnt in triples1.items():
        tensor_g[ai, ui, vi] = float(cnt) / float(n_obs1)
    if amplitude:
        return np.sqrt(np.maximum(H0_g, 0.0)), {
            inv_sym[i]: np.sqrt(np.maximum(tensor_g[i], 0.0)) for i in range(len(inv_sym))
        }
    return H0_g, {inv_sym[i]: tensor_g[i] for i in range(len(inv_sym))}


@dataclass(frozen=True)
class CPTPBornQMPSModel:
    """Right-polar CPTP-normalized Born-QMPS sequence model fitted from Hankel symbol slices."""

    kraus_operators: Dict[Any, np.ndarray]
    raw_wfa_operators: Dict[Any, np.ndarray]
    symbols: Tuple[Any, ...]
    initial_state: np.ndarray
    wfa_initial_vector: np.ndarray
    wfa_final_vector: np.ndarray
    cptp_completeness_error: float
    min_gram_eigenvalue: float
    rank: int
    eps: float
    hankel_singular_values: Tuple[float, ...]

    def next_symbol_probs(self, state: Optional[np.ndarray] = None) -> Dict[Any, float]:
        """Exact Born next-symbol probabilities P(a | phi) = ||K_a phi||_2^2 >= 0."""
        phi = self.initial_state if state is None else np.asarray(state, dtype=np.float64).ravel()
        nrm = float(np.linalg.norm(phi))
        if nrm > 1e-30:
            phi = phi / nrm
        return {sym: float(np.sum(np.square(self.kraus_operators[sym] @ phi))) for sym in self.symbols}

    def step(self, state: np.ndarray, symbol: Any) -> Tuple[np.ndarray, float]:
        """Update pure state phi -> K_a phi / ||K_a phi||_2 and return (new_state, prob)."""
        phi = np.asarray(state, dtype=np.float64).ravel()
        nrm = float(np.linalg.norm(phi))
        if nrm > 1e-30:
            phi = phi / nrm
        nxt = self.kraus_operators[symbol] @ phi
        prob = float(np.sum(np.square(nxt)))
        if prob > 1e-30:
            return nxt / np.sqrt(prob), prob
        return phi.copy(), 0.0

    def sequence_probability(self, seq: Sequence[Any], state: Optional[np.ndarray] = None) -> float:
        """Exact Born probability ||K_{a_L} ... K_{a_1} phi_0||_2^2 >= 0 for a symbol sequence."""
        phi = self.initial_state.copy() if state is None else np.asarray(state, dtype=np.float64).ravel().copy()
        nrm = float(np.linalg.norm(phi))
        if nrm > 1e-30:
            phi /= nrm
        for sym in seq:
            phi = self.kraus_operators[sym] @ phi
        return float(np.sum(np.square(phi)))

    def raw_wfa_score(self, seq: Sequence[Any]) -> float:
        """Unconstrained truncated Hankel WFA score (may go negative under rank truncation)."""
        vec = self.wfa_initial_vector.copy()
        for sym in seq:
            vec = self.raw_wfa_operators[sym] @ vec
        return float(np.dot(self.wfa_final_vector, vec))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbols": [str(s) for s in self.symbols],
            "rank": int(self.rank),
            "eps": float(self.eps),
            "cptp_completeness_error": float(self.cptp_completeness_error),
            "min_gram_eigenvalue": float(self.min_gram_eigenvalue),
            "hankel_singular_values": [float(s) for s in self.hankel_singular_values],
        }


def fit_cptp_born_qmps(
    hankel_symbol_matrices: Union[Mapping[Any, Any], Sequence[Any], np.ndarray],
    rank: int,
    eps: float = 1e-10,
    *,
    hankel_base: Optional[Any] = None,
) -> CPTPBornQMPSModel:
    """Fit a strictly positive right-polar CPTP Born-QMPS from Hankel symbol matrices ``{H_a}``.

    Computes the rank-``r`` balanced Hankel spectral realization ``K_a^{(0)} = (S_r^{-1/2} U_r^T H_a V_r S_r^{-1/2})^T``
    and projects the operator bank onto the exact CPTP Stiefel manifold via right-polar normalization

    .. math::

        K_a \\leftarrow K_a^{(0)} \\left( \\sum_b (K_b^{(0)})^\\top K_b^{(0)} + \\varepsilon I_r \\right)^{-1/2},

    guaranteeing strict positivity ``P(a | \\phi) = \\|K_a \\phi\\|_2^2 \\ge 0`` and completeness
    ``\\sum_a K_a^\\top K_a \\approx I_r`` (zero negative-probability blowups compared to raw
    truncated Hankel weighted finite automata).
    """
    r_req = int(rank)
    eps_f = float(eps)
    if r_req < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    if eps_f <= 0.0 or not np.isfinite(eps_f):
        raise ValueError(f"eps must be finite and strictly positive, got {eps}")

    if isinstance(hankel_symbol_matrices, Mapping):
        if not hankel_symbol_matrices:
            raise ValueError("hankel_symbol_matrices must be non-empty.")
        symbols = tuple(hankel_symbol_matrices.keys())
        mats = [_as_numpy_array(hankel_symbol_matrices[k], complex_ok=False) for k in symbols]
    elif isinstance(hankel_symbol_matrices, np.ndarray) and hankel_symbol_matrices.ndim == 3:
        if hankel_symbol_matrices.shape[0] < 1:
            raise ValueError("hankel_symbol_matrices must be non-empty.")
        symbols = tuple(range(hankel_symbol_matrices.shape[0]))
        mats = [_as_numpy_array(hankel_symbol_matrices[i], complex_ok=False) for i in range(hankel_symbol_matrices.shape[0])]
    else:
        raw_seq = list(hankel_symbol_matrices)
        if not raw_seq:
            raise ValueError("hankel_symbol_matrices must be non-empty.")
        symbols = tuple(range(len(raw_seq)))
        mats = [_as_numpy_array(m, complex_ok=False) for m in raw_seq]

    shape0 = mats[0].shape
    if mats[0].ndim != 2 or shape0[0] < 1 or shape0[1] < 1:
        raise ValueError(f"Expected 2D Hankel symbol matrices, got shape {shape0}")
    for idx, m in enumerate(mats):
        if m.shape != shape0:
            raise ValueError(f"Symbol matrix {idx} shape mismatch: {m.shape} vs {shape0}")
        if not np.all(np.isfinite(m)):
            raise ValueError(f"Symbol matrix {idx} contains NaN or Inf.")

    H_stack = np.stack(mats, axis=0)  # (V, n_p, n_f)
    if hankel_base is not None:
        H_base = _as_numpy_array(hankel_base, complex_ok=False)
        if H_base.shape != shape0:
            raise ValueError(f"hankel_base shape {H_base.shape} != symbol matrix shape {shape0}")
    else:
        H_base = np.sum(H_stack, axis=0)

    n_p, n_f = shape0
    r = min(r_req, n_p, n_f)
    U, sv, Vt = np.linalg.svd(H_base, full_matrices=False)
    sv_max = float(sv[0]) if sv.size > 0 else 0.0

    # Fallback to concatenated row/col subspace SVD if H_sum cancelled out
    if sv_max <= 1e-15 or int(np.sum(sv > 1e-12 * sv_max)) < r:
        H_horiz = np.concatenate(mats, axis=1)
        H_vert = np.concatenate(mats, axis=0)
        U_h, sv_h, _ = np.linalg.svd(H_horiz, full_matrices=False)
        _, _, Vt_v = np.linalg.svd(H_vert, full_matrices=False)
        U_r = U_h[:, :r]
        V_r = Vt_v[:r, :].T
        sv_r = np.maximum(sv_h[:r], eps_f)
        inv_sqrt_sv = 1.0 / np.sqrt(sv_r + eps_f)
        sv_report = sv_h
    else:
        U_r = U[:, :r]
        V_r = Vt[:r, :].T
        sv_r = sv[:r]
        inv_sqrt_sv = 1.0 / np.sqrt(np.maximum(sv_r, 0.0) + eps_f)
        sv_report = sv

    # Vectorized balanced spectral realization: A_a = S_r^{-1/2} U_r^T H_a V_r S_r^{-1/2}
    # Transpose K_a^(0) = A_a^T aligns forward chronological updates with left-multiplication K_{a_t} phi.
    left_proj = (inv_sqrt_sv[:, None]) * U_r.T  # (r, n_p)
    right_proj = V_r * inv_sqrt_sv[None, :]  # (n_f, r)
    A_stack = np.matmul(left_proj[None, :, :], np.matmul(H_stack, right_proj[None, :, :]))  # (V, r, r)
    K0_stack = np.swapaxes(A_stack, -1, -2)  # (V, r, r)

    # Right-polar CPTP normalization: K_a <- K_a^(0) (sum_b K_b^(0)^T K_b^(0) + eps I)^{-1/2}
    gram = np.sum(np.matmul(np.swapaxes(K0_stack, -1, -2), K0_stack), axis=0)
    gram = 0.5 * (gram + gram.T)
    g_ev, g_vec = np.linalg.eigh(gram)
    min_gram_ev = float(g_ev[0])
    inv_sqrt_gram = (g_vec * (1.0 / np.sqrt(np.maximum(g_ev, 0.0) + eps_f))[None, :]) @ g_vec.T
    inv_sqrt_gram = 0.5 * (inv_sqrt_gram + inv_sqrt_gram.T)

    K_cptp_stack = np.matmul(K0_stack, inv_sqrt_gram[None, :, :])
    completeness = np.sum(np.matmul(np.swapaxes(K_cptp_stack, -1, -2), K_cptp_stack), axis=0)
    cptp_err = float(np.linalg.norm(completeness - np.eye(r, dtype=np.float64), ord="fro"))

    # Marginal past/future WFA vectors and normalized initial pure state phi_0
    h_fut = np.sum(H_base, axis=0)
    h_past = np.sum(H_base, axis=1)
    wfa_init = right_proj.T @ h_fut  # alpha_0^T = h_fut^T V S^{-1/2}
    wfa_final = left_proj @ h_past  # omega = S^{-1/2} U^T h_past

    phi0 = wfa_init.copy()
    phi0_norm = float(np.linalg.norm(phi0))
    if phi0_norm <= 1e-15:
        phi0 = np.zeros(r, dtype=np.float64)
        phi0[0] = 1.0
    else:
        phi0 = phi0 / phi0_norm

    kraus_ops = {sym: K_cptp_stack[idx].copy() for idx, sym in enumerate(symbols)}
    raw_ops = {sym: K0_stack[idx].copy() for idx, sym in enumerate(symbols)}

    return CPTPBornQMPSModel(
        kraus_operators=kraus_ops,
        raw_wfa_operators=raw_ops,
        symbols=symbols,
        initial_state=phi0,
        wfa_initial_vector=wfa_init,
        wfa_final_vector=wfa_final,
        cptp_completeness_error=cptp_err,
        min_gram_eigenvalue=min_gram_ev,
        rank=r,
        eps=eps_f,
        hankel_singular_values=tuple(float(s) for s in sv_report),
    )


__all__ = [
    "BottFluxReport",
    "CPTPBornQMPSModel",
    "FreeAntipodalityReport",
    "LayerStreamFreeTopologyReport",
    "LayerTransitionFreeReport",
    "PastFutureHankelReport",
    "bott_flux_obstruction",
    "build_hankel_symbol_matrices",
    "fit_cptp_born_qmps",
    "free_probability_antipodality",
    "fuzzy_sphere_generators",
    "layer_stream_free_topology_scan",
    "past_future_renyi2_hankel_audit",
]

"""One-Port & Two-Port Lanczos / Stieltjes Echo Tomography & Localization Trapping Auditor.

Implements exact inverse-scattering reconstruction of inaccessible Hermitian tridiagonal
(Jacobi) chains ``J = tridiag(h, Omega, h)`` purely from boundary echo moments or complex
coherent return amplitudes ``G(t) = <0 | exp(-i J t) | 0>``:

  1. ``reconstruct_jacobi_from_moments(moments)``: exact Chebyshev/Stieltjes moment-to-Jacobi
     reconstruction supporting both ``2n`` (known-length) and ``2n + 1`` (unknown-depth
     termination-certifying!) one-port moments.
  2. ``audit_universal_echo_scaling(moments_ref, moments_shifted)``: tests whether a shift
     rescales the entire reachable chain uniformly ``J(u) = r(u) J(0)`` (sites AND bonds),
     pinpoints the earliest break depth, and evaluates the exact Geronimus bound-state
     trapping probability (reducing to ``[1 - (h_0 / Delta)^2]_+^2`` for matched links).
  3. ``reconstruct_two_port_coupled_jacobi(moments_2x2)``: exact ``O(K^2)`` block Schur
     complement ``G_{AB}(z)^{-1} = z V(z)`` decoupling two coupled chains ``(J_A, J_B)``
     in situ without disconnecting their bridge ``h_AB``, recovering signed ``h_AB``,
     detecting hidden multi-hop bypass leakage ``max_{m>=2} |V_m[0,1]|``, and computing
     the two-observer Geronimus communication-horizon trapping probability.
  4. ``reconstruct_jacobi_from_time_echo(t, echo, max_sites)``: SVD-ESPRIT + Spectral-Lanczos
     reconstruction directly from equispaced complex time-domain port echoes (zero numerical
     differentiation, automatic Anderson/Tamm localization depth detection).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class JacobiReconstruction:
    """Reconstructed hidden n-site Jacobi chain from 1-port moments or time-domain echoes."""

    onsite: np.ndarray        # shape (n,): diagonal energies Omega_0 .. Omega_{n-1}
    hops: np.ndarray          # shape (n - 1,): strictly positive bond couplings h_0 .. h_{n-2}
    effective_depth: int      # reachable chain length before a zero bond truncates the Krylov space
    moment_rel_error: float   # max relative error replaying moments/echo through reconstructed J
    certified_termination: bool = False  # True iff a zero bond (b_d == 0) was certified via sigma_{d,d} <= tol


@dataclass(frozen=True)
class EchoScalingAudit:
    """Universal-scaling and port-trapping audit comparing two 1-port echo states."""

    inferred_rate_ratio: float          # r = Omega_0(u) / Omega_0(0) from 1st moment
    universal_scaling_holds: bool       # True iff J(u) == r * J(0) across ALL sites and bonds
    max_onsite_rel_defect: float        # max_i |Omega_i(u) - r*Omega_i(0)| / scale
    max_hop_rel_defect: float           # max_i |h_i(u) - r*h_i(0)| / scale
    first_break_depth: int              # -1 if universal, else smallest site/bond depth breaking r-scaling
    port_detuning: float                # |Omega_0(u) - mean(Omega_{1:}(u))|
    port_hopping: float                 # h_0(u)
    trapped_probability: float          # Exact Geronimus / Tamm bound-state trapping probability
    ref_chain: JacobiReconstruction
    shifted_chain: JacobiReconstruction

    def to_dict(self) -> Dict[str, object]:
        return {
            "inferred_rate_ratio": float(self.inferred_rate_ratio),
            "universal_scaling_holds": bool(self.universal_scaling_holds),
            "max_onsite_rel_defect": float(self.max_onsite_rel_defect),
            "max_hop_rel_defect": float(self.max_hop_rel_defect),
            "first_break_depth": int(self.first_break_depth),
            "port_detuning": float(self.port_detuning),
            "port_hopping": float(self.port_hopping),
            "trapped_probability": float(self.trapped_probability),
        }


@dataclass(frozen=True)
class TwoPortEchoReport:
    """Non-invasive in-situ decoupling of two coupled chains from 2x2 boundary echo moments."""

    bridge_coupling: float              # Exact signed direct bridge coupling h_AB = -V_1[0, 1]
    bypass_leakage: float               # max_{m>=2} |V_m[0, 1]| (0 iff strictly direct bridge, >0 if bypass!)
    first_bypass_order: int             # -1 if clean direct bridge, else smallest m >= 2 with |V_m[0,1]| > tol
    chain_a: JacobiReconstruction
    chain_b: JacobiReconstruction
    rate_ratio_b_over_a: float          # Omega_{B,0} / Omega_{A,0}
    two_observer_trapped_prob: float    # Exact Geronimus trapping probability across (h_AB, h_B, Delta_AB)


def geronimus_trapped_probability(detuning: float, h_port: float, h_bulk: float) -> float:
    """Exact semi-infinite bound-state trapping probability for port hopping ``h_port`` into bulk ``h_bulk``.

    Solves the exact Geronimus impurity quadratic ``(1 - gamma) rho^2 - (|Delta|/h_bulk) rho + 1 = 0``
    with ``gamma = (h_port / h_bulk)^2`` for ``|rho| < 1``:
      - Bound state exists iff ``|Delta| > h_bulk * (2 - gamma)`` (for ``gamma <= 2``; always for ``gamma > 2``).
      - Matched link ``h_port == h_bulk`` (``gamma = 1``) reduces identically to ``[1 - (h_port / Delta)^2]_+^2``.
    """
    delta = abs(float(detuning))
    hp = abs(float(h_port))
    hb = abs(float(h_bulk))
    if hb <= 1e-15:
        return 1.0 if delta > 1e-15 else 0.0
    if hp <= 1e-15:
        return 1.0
    gamma = (hp / hb) ** 2
    if abs(gamma - 1.0) <= 1e-12:
        return float((1.0 - (hp / delta) ** 2) ** 2) if delta > hp else 0.0
    crit = hb * (2.0 - gamma)
    if gamma <= 2.0 and delta <= crit + 1e-14:
        return 0.0
    # Solve (1 - gamma) rho^2 - (delta / hb) rho + 1 = 0 for the unique root in (0, 1)
    a = 1.0 - gamma
    b = -(delta / hb)
    disc = max(0.0, b * b - 4.0 * a)
    sd = float(np.sqrt(disc))
    # Numerically stable root in (0, 1): 2 / (|b| + sqrt(b^2 - 4a))
    rho = 2.0 / (abs(b) + sd)
    if not (0.0 <= rho < 1.0):
        return 0.0
    r2 = rho * rho
    amp = (1.0 - r2) / max(1e-15, 1.0 - (1.0 - gamma) * r2)
    return float(np.clip(amp * amp, 0.0, 1.0))


def jacobi_moments(onsite: Sequence[float], hops: Sequence[float], n_moments: int | None = None) -> np.ndarray:
    """Compute exact 1-port moments ``m_k = <0 | J^k | 0>`` for ``k = 0 .. n_moments - 1``."""
    a = np.asarray(onsite, dtype=np.float64).reshape(-1)
    h = np.asarray(hops, dtype=np.float64).reshape(-1)
    n = a.shape[0]
    if h.shape[0] != max(0, n - 1):
        raise ValueError(f"Expected {max(0, n - 1)} hops for {n} sites, got {h.shape[0]}.")
    m_len = 2 * n if n_moments is None else int(n_moments)
    v = np.zeros(n, dtype=np.float64)
    v[0] = 1.0
    out = np.empty(m_len, dtype=np.float64)
    for k in range(m_len):
        out[k] = v[0]
        if k + 1 < m_len:
            nv = a * v
            if n > 1:
                nv[1:] += h * v[:-1]
                nv[:-1] += h * v[1:]
            v = nv
    return out


def reconstruct_jacobi_from_moments(
    moments: Sequence[float],
    *,
    tol: float = 1e-12,
) -> JacobiReconstruction:
    """Exact Chebyshev / Stieltjes inverse-scattering recovery of ``J = tridiag(h, Omega, h)``.

    Accepts either ``2n`` moments (recovering up to ``n`` sites) or ``2n + 1`` moments (also
    testing ``sigma_{n,n} <= tol`` to certify chain termination ``b_{n-1} == 0`` for unknown depth!).
    """
    m = np.asarray(moments, dtype=np.float64).reshape(-1)
    if m.size < 2:
        raise ValueError(f"Need at least 2 moments, got {m.size}.")
    if m[0] <= 0.0 or not np.all(np.isfinite(m)):
        raise ValueError("Moments must be finite with strictly positive m_0.")
    m = m / m[0]
    L = m.size
    n = L // 2
    has_term_check = (L % 2 == 1)
    scale = max(1.0, float(np.max(np.abs(m[: min(3, L)]))))

    sigma = np.zeros((n + 2, L), dtype=np.float64)
    sigma[0, :] = m
    alpha = np.zeros(n, dtype=np.float64)
    beta = np.zeros(max(0, n), dtype=np.float64)

    alpha[0] = m[1]
    depth = 1
    certified_term = False
    for k in range(1, n + (1 if has_term_check else 0)):
        max_l = L - k
        if k >= max_l:
            break
        prev_beta = beta[k - 2] if k >= 2 else 0.0
        for l in range(k, max_l):
            sigma[k, l] = sigma[k - 1, l + 1] - alpha[k - 1] * sigma[k - 1, l]
            if k >= 2:
                sigma[k, l] -= prev_beta * sigma[k - 2, l]
        denom = sigma[k - 1, k - 1]
        m_scale = abs(float(m[2 * k])) if (2 * k) < L else scale ** (2 * k)
        if denom <= 0.0 or sigma[k, k] <= tol * max(1.0, abs(denom) * scale * scale, m_scale):
            certified_term = True
            break
        if k == n:
            # Odd 2n+1 moment present and sigma[n, n] > tol => chain continues deeper than n!
            certified_term = False
            break
        beta[k - 1] = sigma[k, k] / denom
        alpha[k] = sigma[k, k + 1] / sigma[k, k] - sigma[k - 1, k] / denom
        depth = k + 1

    onsite = alpha[:depth].copy()
    hops = np.sqrt(np.maximum(0.0, beta[: max(0, depth - 1)]))
    replayed = jacobi_moments(onsite, hops, n_moments=min(L, 2 * depth + (1 if certified_term else 0)))
    ref_m = m[: replayed.size]
    rel_err = float(np.max(np.abs(replayed - ref_m) / np.maximum(1.0, np.abs(ref_m))))
    return JacobiReconstruction(
        onsite=onsite,
        hops=hops,
        effective_depth=depth,
        moment_rel_error=rel_err,
        certified_termination=certified_term,
    )


def audit_universal_echo_scaling(
    moments_ref: Sequence[float],
    moments_shifted: Sequence[float],
    *,
    rel_tol: float = 1e-6,
) -> EchoScalingAudit:
    """Test whether a shift between two 1-port echo snapshots scales the ENTIRE chain uniformly."""
    ref = reconstruct_jacobi_from_moments(moments_ref)
    shf = reconstruct_jacobi_from_moments(moments_shifted)
    d_min = min(ref.effective_depth, shf.effective_depth)
    if abs(ref.onsite[0]) < 1e-15:
        raise ValueError("Reference port onsite energy Omega_0 is zero; rate ratio undefined.")
    r = float(shf.onsite[0] / ref.onsite[0])

    scale_e = max(1e-12, float(np.max(np.abs(ref.onsite[:d_min]))))
    onsite_def = np.abs(shf.onsite[:d_min] - r * ref.onsite[:d_min]) / scale_e
    if d_min > 1:
        scale_h = max(1e-12, float(np.max(np.abs(ref.hops[: d_min - 1]))))
        hop_def = np.abs(shf.hops[: d_min - 1] - r * ref.hops[: d_min - 1]) / scale_h
    else:
        hop_def = np.zeros(0, dtype=np.float64)

    max_o = float(np.max(onsite_def)) if onsite_def.size else 0.0
    max_h = float(np.max(hop_def)) if hop_def.size else 0.0
    universal = bool(ref.effective_depth == shf.effective_depth and max_o <= rel_tol and max_h <= rel_tol)

    first_break = -1
    if not universal:
        for k in range(d_min):
            if k > 0 and onsite_def[k] > rel_tol:
                first_break = k
                break
            if k < hop_def.size and hop_def[k] > rel_tol:
                first_break = k
                break
        if first_break == -1:
            first_break = d_min

    if shf.effective_depth >= 2:
        bulk_gap = float(np.mean(shf.onsite[1:]))
        detuning = abs(float(shf.onsite[0]) - bulk_gap)
        h0 = float(shf.hops[0])
        h_bulk = float(np.mean(shf.hops[1:])) if shf.effective_depth >= 3 else h0
        trap = geronimus_trapped_probability(detuning, h0, h_bulk)
    else:
        detuning, h0, trap = 0.0, 0.0, 0.0

    return EchoScalingAudit(
        inferred_rate_ratio=r,
        universal_scaling_holds=universal,
        max_onsite_rel_defect=max_o,
        max_hop_rel_defect=max_h,
        first_break_depth=first_break,
        port_detuning=detuning,
        port_hopping=h0,
        trapped_probability=trap,
        ref_chain=ref,
        shifted_chain=shf,
    )


def reconstruct_two_port_coupled_jacobi(
    moments_2x2: np.ndarray,
    *,
    tol: float = 1e-10,
) -> TwoPortEchoReport:
    """Non-invasively decouple two coupled chains ``(J_A, J_B)`` and bridge ``h_AB`` from 2x2 echo moments.

    Given ``M_k = Pi^T H^k Pi`` (shape ``(K + 1, 2, 2)``, ``M_0 = I_2``), computes the exact
    formal inverse ``V(z) = (sum M_k z^{-k})^{-1}`` via ``V_0 = I_2, V_m = -sum_{j=1}^m M_j V_{m-j}``.
    Then ``-V_1[0, 1] = h_AB`` (signed!), ``V_m[0, 1] == 0`` for all ``m >= 2`` iff no multi-hop
    bypass exists, and inverting the scalar diagonal series ``V_m[0, 0]`` and ``V_m[1, 1]`` yields
    the exact isolated 1-port moments of ``J_A`` and ``J_B`` without disconnecting ``h_AB``.
    """
    M = np.asarray(moments_2x2, dtype=np.float64)
    if M.ndim != 3 or M.shape[1:] != (2, 2) or M.shape[0] < 3:
        raise ValueError(f"Expected moments_2x2 of shape (K+1 >= 3, 2, 2), got {M.shape}.")
    L = M.shape[0]
    # Normalize M_0 -> I_2 if scaled
    if not np.allclose(M[0], np.eye(2), atol=1e-9):
        M0_inv = np.linalg.inv(M[0])
        M = np.einsum("ij,kjl->kil", M0_inv, M)

    # 2x2 formal power-series inversion: V_0 = I_2, V_m = -sum_{j=1}^m M_j @ V_{m-j}
    V = np.zeros_like(M)
    V[0] = np.eye(2, dtype=np.float64)
    for m in range(1, L):
        acc = np.zeros((2, 2), dtype=np.float64)
        for j in range(1, m + 1):
            acc += M[j] @ V[m - j]
        V[m] = -acc

    h_ab = float(-V[1, 0, 1])
    off_tail = np.abs(V[2:, 0, 1]) if L > 2 else np.zeros(0)
    bypass_leak = float(np.max(off_tail)) if off_tail.size else 0.0
    first_bypass = -1
    for idx, val in enumerate(off_tail):
        if val > tol:
            first_bypass = idx + 2
            break

    def _invert_scalar_series(v_diag: np.ndarray) -> np.ndarray:
        g = np.zeros_like(v_diag)
        g[0] = 1.0
        for m in range(1, len(v_diag)):
            g[m] = -float(np.dot(v_diag[1 : m + 1], g[m - 1 :: -1]))
        return g

    m_a = _invert_scalar_series(V[:, 0, 0])
    m_b = _invert_scalar_series(V[:, 1, 1])
    rec_a = reconstruct_jacobi_from_moments(m_a, tol=tol)
    rec_b = reconstruct_jacobi_from_moments(m_b, tol=tol)

    rate_ratio = float(rec_b.onsite[0] / rec_a.onsite[0]) if abs(rec_a.onsite[0]) > 1e-15 else float("nan")
    delta_ab = abs(float(rec_a.onsite[0]) - float(rec_b.onsite[0]))
    h_b_bulk = float(np.mean(rec_b.hops)) if rec_b.hops.size > 0 else abs(h_ab)
    trap = geronimus_trapped_probability(delta_ab, h_ab, h_b_bulk)

    return TwoPortEchoReport(
        bridge_coupling=h_ab,
        bypass_leakage=bypass_leak,
        first_bypass_order=first_bypass,
        chain_a=rec_a,
        chain_b=rec_b,
        rate_ratio_b_over_a=rate_ratio,
        two_observer_trapped_prob=trap,
    )


def reconstruct_jacobi_from_time_echo(
    t: Sequence[float],
    echo: Sequence[complex],
    *,
    max_sites: int = 8,
    svd_tol: float = 1e-10,
) -> JacobiReconstruction:
    """Reconstruct a hidden Jacobi chain directly from an equispaced complex time echo ``G(t) = <0|e^{-iJt}|0>``.

    Uses SVD-ESPRIT on the shift-invariant Hankel pencil ``(H_0, H_1)`` (zero numerical differentiation!)
    to extract active spectral eigenfrequencies and positive port weights, followed by exact
    full-reorthogonalization Spectral-Lanczos to recover ``(onsite, hops)`` cleanly.
    """
    t_arr = np.asarray(t, dtype=np.float64).reshape(-1)
    g = np.asarray(echo, dtype=np.complex128).reshape(-1)
    if t_arr.size != g.size or t_arr.size < 6:
        raise ValueError("Need matching time and echo arrays of length >= 6.")
    dt = float(t_arr[1] - t_arr[0])
    if dt <= 0.0 or not np.allclose(np.diff(t_arr), dt, rtol=1e-4, atol=1e-9):
        raise ValueError("Time grid t must be strictly increasing and uniformly spaced.")

    L_sig = g.size
    win = max(int(max_sites) + 2, L_sig // 2)
    win = min(win, L_sig - 2)
    ncols = L_sig - win
    # Build Hankel matrix H[r, c] = g[r + c], split into H0 = H[:-1], H1 = H[1:]
    idx = np.arange(win)[:, None] + np.arange(ncols)[None, :]
    H = g[idx]
    H0 = H[:-1, :]
    H1 = H[1:, :]

    U, s, Vh = np.linalg.svd(H0, full_matrices=False)
    r_eff = int(np.sum(s > svd_tol * max(1e-15, float(s[0]))))
    r_eff = max(1, min(r_eff, int(max_sites), U.shape[1]))
    Ur = U[:, :r_eff]
    sr = s[:r_eff]
    Vr = Vh[:r_eff, :].conj().T

    # Shift operator Z = diag(1/sr) Ur^H H1 Vr has eigenvalues exp(-i lambda_j dt)
    Z = ((Ur.conj().T @ H1) @ Vr) / sr[:, None]
    poles = np.linalg.eigvals(Z)
    lambdas = np.sort(-np.angle(poles) / dt)

    # Solve Vandermonde system V @ w = g for spectral port weights w_j >= 0
    V_mat = np.exp(-1j * np.outer(t_arr, lambdas))
    w_complex, _, _, _ = np.linalg.lstsq(V_mat, g, rcond=None)
    w = np.maximum(0.0, w_complex.real)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-15:
        raise ValueError("Extracted spectral weights vanished; check echo signal.")
    w = w / w_sum

    # Full-reorthogonalization Spectral-Lanczos on diagonal matrix diag(lambdas) with start vector sqrt(w)
    Q = np.zeros((r_eff, r_eff), dtype=np.float64)
    q = np.sqrt(w)
    q = q / np.linalg.norm(q)
    alpha = np.zeros(r_eff, dtype=np.float64)
    beta = np.zeros(max(0, r_eff - 1), dtype=np.float64)
    depth = 0
    for k in range(r_eff):
        Q[:, k] = q
        depth = k + 1
        v = lambdas * q
        a_k = float(np.dot(q, v))
        alpha[k] = a_k
        v = v - a_k * q
        if k > 0:
            v = v - beta[k - 1] * Q[:, k - 1]
        # Full reorthogonalization (two passes of MGS) for machine-precision Jacobi recovery
        for _ in range(2):
            v = v - Q[:, : k + 1] @ (Q[:, : k + 1].T @ v)
        b_k = float(np.linalg.norm(v))
        if k + 1 < r_eff:
            if b_k <= svd_tol:
                break
            beta[k] = b_k
            q = v / b_k

    onsite = alpha[:depth].copy()
    hops = beta[: max(0, depth - 1)].copy()
    # Replay time echo and measure max relative error
    J_rec = np.diag(onsite)
    if depth > 1:
        J_rec += np.diag(hops, 1) + np.diag(hops, -1)
    ev, evec = np.linalg.eigh(J_rec)
    g_rec = np.exp(-1j * np.outer(t_arr, ev)) @ (evec[0, :] ** 2)
    rel_err = float(np.max(np.abs(g_rec - g / g[0])))
    return JacobiReconstruction(
        onsite=onsite,
        hops=hops,
        effective_depth=depth,
        moment_rel_error=rel_err,
        certified_termination=(depth < int(max_sites)),
    )

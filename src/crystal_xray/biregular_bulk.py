"""Biregular SU(3) Bruhat-Tits Tree Boundary Decoder & Quantum-Cloning Parity Split.

Extends `quartet_bulk.py` (regular trees / Ising boxes) from regular PGL_2(Q_p) trees to
biregular Bruhat-Tits trees T_{d_A, d_B} (e.g., SU(3)(Q_p) with alternating degrees
d_A = p^3 + 1 and d_B = p + 1, Mondal-Parikh-Pradhan-Sengar arXiv:2507.20886, PRD 112),
and links them to Codex's `shared_sky` (046fd652) universal quantum-cloning broadcast law:

1. Exact infinite biregular tree Green's function G = (L + m^2 I)^{-1}:
   - Computes exact alternating step decays (alpha: A->B, beta: B->A), on-site diagonal
     entries (G_A, G_B), and normalized 1-edge correlation r = sqrt(alpha * beta).
2. Calibration-free 3-point Steiner OPE parity invariant C_3(i, j, k):
   - For any three boundary probes (i, j, k) meeting at hidden bulk Steiner tripod z_*,
         C_3(i, j, k) = G_3^{cal}(i, j, k) / sqrt(G_2^{cal}(i, j) G_2^{cal}(j, k) G_2^{cal}(k, i))
     cancels ALL arbitrary unknown positive boundary sensor gains c_i, c_j, c_k > 0 identically
     and converges exponentially in leg depth to two sharply separated constants C_3(A) vs C_3(B)
     (1.000x on regular trees; 1.323x on SU(3)(Q_2) T_{9,3}; 2.595x on SU(3)(Q_3) T_{28,4}).
3. Joint 4-point bridge-length + 3-point junction-parity decoder:
   - Recovers BOTH the exact integer hidden bridge length d(x, y) from the 4-point cross-ratio
     AND the hidden vertex degree types (high_degree vs low_degree) of both internal branch
     points x, y — with an automatic bipartite parity-lock check (d(x, y) % 2 == (type(x) != type(y))).
4. Quantum-cloning vs. classical-broadcast parity split (`shared_sky` bridge):
   - In a tree broadcast channel, optimal 1->b universal quantum cloning has branching-dependent
     contrast eta_Q(b) = (b + 2)/(3b), creating a sharp bulk degree-parity split (1.60x contrast
     and 2.16x correlation-length ratio on T_{9,3}), whereas fundamental classical broadcast
     (eta_cl = 1/3 independent of fan-out) has ratio 1.00x and is completely blind to branching parity.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Literal, Tuple

import numpy as np

VertexType = Literal["A", "B"]


@dataclass(frozen=True)
class BiregularGreensParams:
    """Exact infinite-tree Green's function parameters for (L + m^2 I) G = I on T_{d_A, d_B}."""

    d_a: int
    d_b: int
    m2: float
    alpha: float       # Step ratio A -> B moving away from source
    beta: float        # Step ratio B -> A moving away from source
    g_a: float         # Diagonal Green's entry G(A, A)
    g_b: float         # Diagonal Green's entry G(B, B)
    r_edge: float      # Normalized Pearson correlation per edge sqrt(alpha * beta)
    s_side_a: float    # Infinite cubic side-subtree weight hanging off a Type-A vertex
    s_side_b: float    # Infinite cubic side-subtree weight hanging off a Type-B vertex
    c3_inf_a: float    # Exact boundary-limit calibration-free 3-point OPE for Type-A Steiner meet
    c3_inf_b: float    # Exact boundary-limit calibration-free 3-point OPE for Type-B Steiner meet

    @property
    def ope_parity_ratio(self) -> float:
        return self.c3_inf_b / self.c3_inf_a


def infinite_biregular_greens(d_a: int, d_b: int, m2: float = 0.8) -> BiregularGreensParams:
    """Compute exact closed-form Green's function and boundary 3-pt OPE constants on T_{d_A, d_B}.

    Args:
        d_a: Degree of Type-A (even) vertices (>= 3 for Steiner tripods).
        d_b: Degree of Type-B (odd) vertices (>= 2; >= 3 for Type-B Steiner tripods).
        m2: Strictly positive mass squared (> 0).
    """
    if d_a < 2 or d_b < 2:
        raise ValueError(f"Tree degrees must be >= 2, got d_a={d_a}, d_b={d_b}")
    if m2 <= 0.0:
        raise ValueError(f"Mass squared m2 must be > 0, got {m2}")

    q1, q2 = d_a - 1, d_b - 1
    A = float(d_a) + float(m2)
    B = float(d_b) + float(m2)
    disc = (A * B + q1 - q2) ** 2 - 4.0 * q1 * B * A
    alpha = ((A * B + q1 - q2) - math.sqrt(disc)) / (2.0 * q1 * B)
    beta = 1.0 / (A - q1 * alpha)
    g_a = 1.0 / (A - d_a * alpha)
    g_b = 1.0 / (B - d_b * beta)
    r_edge = math.sqrt(alpha * beta)

    a3, b3 = alpha**3, beta**3
    denom = 1.0 - q1 * q2 * a3 * b3
    s_side_a = a3 * (1.0 + q2 * b3) / denom
    s_side_b = b3 * (1.0 + q1 * a3) / denom

    r2 = alpha * beta

    def _leg_inf(root_type: VertexType) -> float:
        if root_type == "A":
            step1 = (alpha * alpha / beta) * (1.0 + (q2 - 1) * s_side_b)
            step2 = r2 * (1.0 + (q1 - 1) * s_side_a)
        else:
            step1 = (beta * beta / alpha) * (1.0 + (q1 - 1) * s_side_a)
            step2 = r2 * (1.0 + (q2 - 1) * s_side_b)
        return (step1 + step2) / (1.0 - r2)

    c3_inf_a = (g_a**1.5) * (1.0 + max(d_a - 3, 0) * s_side_a + 3.0 * _leg_inf("A"))
    c3_inf_b = (g_b**1.5) * (1.0 + max(d_b - 3, 0) * s_side_b + 3.0 * _leg_inf("B"))

    return BiregularGreensParams(
        d_a=d_a,
        d_b=d_b,
        m2=float(m2),
        alpha=alpha,
        beta=beta,
        g_a=g_a,
        g_b=g_b,
        r_edge=r_edge,
        s_side_a=s_side_a,
        s_side_b=s_side_b,
        c3_inf_a=c3_inf_a,
        c3_inf_b=c3_inf_b,
    )


def biregular_two_point(
    params: BiregularGreensParams,
    start_type: VertexType,
    dist: int,
) -> float:
    """Exact infinite-tree 2-point Green's entry G(u, v) at graph distance `dist` starting from `start_type`."""
    if dist < 0:
        raise ValueError(f"dist must be >= 0, got {dist}")
    val = params.g_a if start_type == "A" else params.g_b
    cur = start_type
    for _ in range(dist):
        if cur == "A":
            val *= params.alpha
            cur = "B"
        else:
            val *= params.beta
            cur = "A"
    return val


def _flip_type(t: VertexType, steps: int = 1) -> VertexType:
    if steps % 2 == 0:
        return t
    return "B" if t == "A" else "A"


def biregular_finite_leg_ope(
    params: BiregularGreensParams,
    meet_type: VertexType,
    leg_lengths: Tuple[int, int, int],
    *,
    sensor_gains: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Tuple[float, float]:
    """Exact infinite-tree cubic Witten 3-point correlator and calibration-free OPE ratio C_3(i, j, k).

    Sums G(i, z) G(j, z) G(k, z) over ALL infinitely many vertices z of T_{d_A, d_B} for three
    boundary observers (i, j, k) at finite (possibly unequal) leg lengths (L_i, L_j, L_k) from their
    Steiner tripod z_* of type `meet_type`, multiplied by unknown positive sensor gains c_i, c_j, c_k.

    Returns `(g3_calibrated, c3_calibration_free)`.
    """
    l_i, l_j, l_k = (int(v) for v in leg_lengths)
    if min(l_i, l_j, l_k) < 1:
        raise ValueError(f"All leg lengths must be >= 1, got {leg_lengths}")
    c_i, c_j, c_k = (float(g) for g in sensor_gains)
    if min(c_i, c_j, c_k) <= 0.0:
        raise ValueError("Sensor gains must be strictly positive")

    d_meet = params.d_a if meet_type == "A" else params.d_b
    if d_meet < 3:
        raise ValueError(f"Steiner tripod requires meet degree >= 3, got d={d_meet} for type {meet_type}")

    # Exact calibrated 2-point boundary correlators between pairs through z_*
    g_z = params.g_a if meet_type == "A" else params.g_b
    g_iz = biregular_two_point(params, meet_type, l_i)
    g_jz = biregular_two_point(params, meet_type, l_j)
    g_kz = biregular_two_point(params, meet_type, l_k)

    # Exact Markov factorization through z_*: G(i, j) = G(i, z_*) G(z_*, j) / G(z_*, z_*)
    g2_ij = c_i * c_j * (g_iz * g_jz / g_z)
    g2_jk = c_j * c_k * (g_jz * g_kz / g_z)
    g2_ki = c_k * c_i * (g_kz * g_iz / g_z)

    # Exact sum over all z in T_inf divided by (G(i, z_*) G(j, z_*) G(k, z_*)):
    # 1. z = z_* plus its (d_meet - 3) side subtrees
    s_meet = params.s_side_a if meet_type == "A" else params.s_side_b
    total_ratio = 1.0 + (d_meet - 3) * s_meet

    # 2. Each of the 3 finite legs of length L_m (including all infinite side subtrees hanging off it!)
    for L_m in (l_i, l_j, l_k):
        cur_type = meet_type
        weight = 1.0
        for step in range(1, L_m + 1):
            if cur_type == "A":
                # Stepping A -> B: toward observer m divides by beta, away from other 2 multiplies by alpha^2
                weight *= (params.alpha * params.alpha) / params.beta
                cur_type = "B"
                q_here = params.d_b - 1
                s_here = params.s_side_b
            else:
                # Stepping B -> A: toward observer m divides by alpha, away from other 2 multiplies by beta^2
                weight *= (params.beta * params.beta) / params.alpha
                cur_type = "A"
                q_here = params.d_a - 1
                s_here = params.s_side_a

            if step < L_m:
                # Internal node on leg: (q_here - 1) side subtrees step away from all 3 observers
                total_ratio += weight * (1.0 + (q_here - 1) * s_here)
            else:
                # Observer endpoint itself: all q_here onward subtrees step away from all 3 observers!
                total_ratio += weight * (1.0 + q_here * s_here)

    g3_cal = (c_i * c_j * c_k) * (g_iz * g_jz * g_kz) * total_ratio
    c3_free = g3_cal / math.sqrt(g2_ij * g2_jk * g2_ki)
    return g3_cal, c3_free


@dataclass(frozen=True)
class BiregularQuartetDecodeResult:
    """Decoded hidden bridge length and both internal junction parities from boundary correlators."""

    bridge_length_est: float
    bridge_length_int: int
    c3_left_meet: float
    c3_right_meet: float
    left_type_est: VertexType
    right_type_est: VertexType
    parity_lock_consistent: bool
    loop_defect: float


def decode_biregular_quartet_boundary(
    params: BiregularGreensParams,
    g2_cal_4x4: np.ndarray,
    g3_left_cal: float,
    g3_right_cal: float,
) -> BiregularQuartetDecodeResult:
    """Recover hidden bridge length d(x, y) AND both junction parities (type(x), type(y)) from boundary data.

    Assumes quartet ordering ((0, 1) | (2, 3)) where:
      - x = meet(0, 1, 2) = meet(0, 1, 3) is the left hidden branch point (`g3_left_cal = G_3(0, 1, 2)`),
      - y = meet(0, 2, 3) = meet(1, 2, 3) is the right hidden branch point (`g3_right_cal = G_3(1, 2, 3)`).
    Works under arbitrary unknown positive boundary sensor gains c_0, c_1, c_2, c_3 > 0 and arbitrary
    unequal external leg lengths!
    """
    R = np.asarray(g2_cal_4x4, dtype=np.float64)
    A = abs(R[0, 1] * R[2, 3])
    B = abs(R[0, 2] * R[1, 3])
    D = abs(R[0, 3] * R[1, 2])
    ordered = sorted([A, B, D], reverse=True)
    p1, p2, p3 = ordered[0], ordered[1], ordered[2]

    # Exact bridge length in tree edge units: every edge multiplies normalized correlation by r_edge = sqrt(alpha*beta)
    log_inv_r = -math.log(params.r_edge)
    bridge_est = 0.5 * math.log(p1 / p2) / log_inv_r
    bridge_int = int(round(bridge_est))
    loop_defect = 0.5 * math.log(p2 / p3) / log_inv_r

    c3_left = float(g3_left_cal) / math.sqrt(abs(R[0, 1] * R[1, 2] * R[2, 0]))
    c3_right = float(g3_right_cal) / math.sqrt(abs(R[1, 2] * R[2, 3] * R[3, 1]))

    midpoint = 0.5 * (params.c3_inf_a + params.c3_inf_b)
    if params.c3_inf_a < params.c3_inf_b:
        left_type: VertexType = "A" if c3_left < midpoint else "B"
        right_type: VertexType = "A" if c3_right < midpoint else "B"
    else:
        left_type = "A" if c3_left >= midpoint else "B"
        right_type = "A" if c3_right >= midpoint else "B"

    parity_consistent = (bridge_int % 2 == 0) == (left_type == right_type)
    return BiregularQuartetDecodeResult(
        bridge_length_est=bridge_est,
        bridge_length_int=bridge_int,
        c3_left_meet=c3_left,
        c3_right_meet=c3_right,
        left_type_est=left_type,
        right_type_est=right_type,
        parity_lock_consistent=parity_consistent,
        loop_defect=loop_defect,
    )


def simulate_biregular_quartet_correlators(
    params: BiregularGreensParams,
    left_type: VertexType,
    bridge_len: int,
    ext_legs: Tuple[int, int, int, int],
    *,
    sensor_gains: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
) -> Tuple[np.ndarray, float, float, VertexType]:
    """Generate exact calibrated 4x4 2-pt matrix and two 3-pt Witten correlators for a hidden quartet."""
    if bridge_len < 1:
        raise ValueError(f"bridge_len must be >= 1, got {bridge_len}")
    right_type = _flip_type(left_type, bridge_len)
    l0, l1, l2, l3 = (int(v) for v in ext_legs)
    gains = np.asarray(sensor_gains, dtype=np.float64)

    # Exact vertex types of the 4 leaves
    t0 = _flip_type(left_type, l0)
    t1 = _flip_type(left_type, l1)
    t2 = _flip_type(right_type, l2)
    t3 = _flip_type(right_type, l3)
    leaf_types: Tuple[VertexType, VertexType, VertexType, VertexType] = (t0, t1, t2, t3)

    dists = [
        [0, l0 + l1, l0 + bridge_len + l2, l0 + bridge_len + l3],
        [l0 + l1, 0, l1 + bridge_len + l2, l1 + bridge_len + l3],
        [l0 + bridge_len + l2, l1 + bridge_len + l2, 0, l2 + l3],
        [l0 + bridge_len + l3, l1 + bridge_len + l3, l2 + l3, 0],
    ]
    G2 = np.zeros((4, 4), dtype=np.float64)
    for u in range(4):
        for v in range(4):
            G2[u, v] = gains[u] * gains[v] * biregular_two_point(params, leaf_types[u], dists[u][v])

    # Left tripod (0, 1, 2) meets at x (type left_type) with legs (l0, l1, bridge_len + l2)
    g3_left, _ = biregular_finite_leg_ope(
        params,
        left_type,
        (l0, l1, bridge_len + l2),
        sensor_gains=(float(gains[0]), float(gains[1]), float(gains[2])),
    )
    # Right tripod (1, 2, 3) meets at y (type right_type) with legs (bridge_len + l1, l2, l3)
    g3_right, _ = biregular_finite_leg_ope(
        params,
        right_type,
        (bridge_len + l1, l2, l3),
        sensor_gains=(float(gains[1]), float(gains[2]), float(gains[3])),
    )
    return G2, g3_left, g3_right, right_type


def biregular_cloning_broadcast_split(d_a: int, d_b: int, hilbert_dim: int = 2) -> Dict[str, float]:
    """Compare quantum universal-cloning broadcast vs. classical broadcast on a biregular tree T_{d_A, d_B}.

    At a bulk junction of degree d = b + 1 (1 incoming edge -> b outgoing branches):
      - Optimal 1->b universal quantum cloner (Werner 1998, `shared_sky`) retains Bloch contrast
            eta_Q(b) = (b + d_H) / (b * (d_H + 1)),
        which drops with fan-out b, creating a sharp contrast & effective-length parity split
        between Type-A (b_A = d_A - 1) and Type-B (b_B = d_B - 1) junctions!
      - Fundamental classical measure-and-prepare broadcast (`shared_sky` N -> inf ceiling) has
            eta_cl = 1 / (d_H + 1)
        independent of fan-out b, giving a 1.000x ratio (blind to bulk branching parity!).
    """
    b_a = d_a - 1
    b_b = d_b - 1
    if b_a < 1 or b_b < 1 or hilbert_dim < 2:
        raise ValueError("Require d_a, d_b >= 2 and hilbert_dim >= 2")

    eta_q_a = (b_a + hilbert_dim) / (b_a * (hilbert_dim + 1.0))
    eta_q_b = (b_b + hilbert_dim) / (b_b * (hilbert_dim + 1.0))
    eta_cl = 1.0 / (hilbert_dim + 1.0)

    len_q_a = -math.log(eta_q_a)
    len_q_b = -math.log(eta_q_b)
    len_cl = -math.log(eta_cl)

    return {
        "d_a": float(d_a),
        "d_b": float(d_b),
        "hilbert_dim": float(hilbert_dim),
        "eta_quantum_a": eta_q_a,
        "eta_quantum_b": eta_q_b,
        "eta_classical": eta_cl,
        "quantum_contrast_ratio_b_over_a": eta_q_b / eta_q_a,
        "classical_contrast_ratio": 1.0,
        "quantum_length_ratio_a_over_b": len_q_a / len_q_b,
        "classical_length_ratio": len_cl / len_cl,
    }


__all__ = [
    "BiregularGreensParams",
    "BiregularQuartetDecodeResult",
    "VertexType",
    "biregular_cloning_broadcast_split",
    "biregular_finite_leg_ope",
    "biregular_two_point",
    "decode_biregular_quartet_boundary",
    "infinite_biregular_greens",
    "simulate_biregular_quartet_correlators",
]

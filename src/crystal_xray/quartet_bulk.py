"""Four-Point Quartet Bulk Reconstruction: Tree Bridge, Loop Excess, and Z2 Frustration Witness.

Given any symmetric correlation matrix R (with |R_uv| in (0, 1]) over visible boundary nodes,
defines additive correlation distance D_uv = -xi * ln |R_uv| and inspects 4-point boundary
quartets (i, j, k, l) through the three external-leg-cancelling boundary pairings:

    A = |R_ij * R_kl|,    B = |R_ik * R_jl|,    D = |R_il * R_jk|.

Ordering the three pairings as P_1 >= P_2 >= P_3 yields three exact, calibration-free,
Z_2 bulk-gauge-invariant observables:

1. Hidden internal bridge length (exact on zero-field Ising trees & p-adic Bruhat-Tits T_p):
       h_bridge = (xi / 2) * ln(P_1 / P_2) >= 0.
2. Bulk loop / non-tree interior witness (Buneman 4-point defect):
       delta_loop = (xi / 2) * ln(P_2 / P_3) >= 0,
   which equals 0 identically on every tree (and every ultrametric p-adic tree T_p),
   can be positive on a loop but misses some signed loops, and
   diverges at exact pi-flux destructive interference (D -> 0).
3. Signed Z_2 bulk frustration holonomy witness (invariant under ALL boundary & bulk spin flips):
       W_sq = R_ij * R_jk * R_kl * R_li  (and its two complementary 4-cycles),
   which is nonnegative on zero-field trees and unfrustrated boxes. A weak frustrated
   edge can still give a positive product. See ising_box_sensor_flux for full tables.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class IsingPlaquetteResult:
    """Exact 1-loop 4-spin Ising plaquette (with arbitrary external legs) boundary readout."""

    t_edges: Tuple[float, float, float, float]  # (t1=x1-x2, t2=y1-y2, t3=x1-y1, t4=x2-y2)
    plaquette_flux_phi: float                   # Phi = t1 * t2 * t3 * t4
    pairings_abs: Tuple[float, float, float]    # (A=|R12 R34|, B=|R13 R24|, D=|R14 R23|)
    tree_bridge_h: float                        # (xi / 2) * ln(P1 / P2)
    loop_witness_delta: float                   # (xi / 2) * ln(P2 / P3) (inf if P3 == 0)
    cycle_holonomy_w: float                     # R12 * R24 * R43 * R31 (boundary-flip invariant!)
    frustrated_detected: bool                   # cycle_holonomy_w < 0
    corr_matrix_4x4: np.ndarray                 # Exact 4x4 boundary correlation matrix


def exact_ising_box_quartet(
    t1: float,
    t2: float,
    t3: float,
    t4: float,
    *,
    ext_legs: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    xi: float = 1.0,
) -> IsingPlaquetteResult:
    """Exact zero-field Ising 4-point correlations for a 1-loop internal plaquette + 4 external legs.

    Vertices: internal 4-cycle (x1, x2, y1, y2) with edge tanh-couplings
      t1 = tanh(beta J_{x1,x2}), t2 = tanh(beta J_{y1,y2}),
      t3 = tanh(beta J_{x1,y1}), t4 = tanh(beta J_{x2,y2}),
    and 4 external boundary spins (i, j, k, l) attached to (x1, x2, y1, y2) via ext_legs (ta, tb, tc, td).

    Setting t4 = 0 recovers the exact 6-vertex tree exchange diagram with internal bridge t3!
    Setting t1=t2=u, t3=v, t4=-v (exact symmetric pi-flux) gives D = 0 identically (destructive
    interference) and W_sq < 0!
    """
    ta, tb, tc, td = (float(v) for v in ext_legs)
    t1, t2, t3, t4 = float(t1), float(t2), float(t3), float(t4)
    phi = t1 * t2 * t3 * t4
    Z = 1.0 + phi
    if abs(Z) < 1e-15:
        raise ValueError("Degenerate plaquette partition function Z = 1 + t1*t2*t3*t4 == 0")

    # Exact closed-form 1-loop Ising correlators on 4-cycle (x1=0, x2=1, y1=2, y2=3)
    r01 = (t1 + t2 * t3 * t4) / Z
    r23 = (t2 + t1 * t3 * t4) / Z
    r02 = (t3 + t1 * t2 * t4) / Z
    r13 = (t4 + t1 * t2 * t3) / Z
    r03 = (t1 * t4 + t3 * t2) / Z
    r12 = (t1 * t3 + t2 * t4) / Z

    # Attach arbitrary external legs (ta, tb, tc, td) -> R_uv = t_u * t_v * R^box_uv
    R = np.eye(4, dtype=np.float64)
    pairs = [
        (0, 1, ta * tb * r01),
        (2, 3, tc * td * r23),
        (0, 2, ta * tc * r02),
        (1, 3, tb * td * r13),
        (0, 3, ta * td * r03),
        (1, 2, tb * tc * r12),
    ]
    for u, v, val in pairs:
        R[u, v] = val
        R[v, u] = val

    A = abs(R[0, 1] * R[2, 3])
    B = abs(R[0, 2] * R[1, 3])
    D = abs(R[0, 3] * R[1, 2])
    ordered = sorted([A, B, D], reverse=True)
    p1, p2, p3 = ordered[0], ordered[1], ordered[2]

    h_bridge = 0.5 * float(xi) * math.log(p1 / p2) if p2 > 1e-300 else float("inf")
    if p3 <= 1e-15 * max(p2, 1e-300):
        delta_loop = float("inf")
    else:
        delta_loop = 0.5 * float(xi) * math.log(p2 / p3)

    # Boundary-flip & bulk-gauge-invariant 4-cycle holonomy: R_01 * R_13 * R_32 * R_20
    w_cycle = float(R[0, 1] * R[1, 3] * R[3, 2] * R[2, 0])
    return IsingPlaquetteResult(
        t_edges=(t1, t2, t3, t4),
        plaquette_flux_phi=phi,
        pairings_abs=(A, B, D),
        tree_bridge_h=h_bridge,
        loop_witness_delta=delta_loop,
        cycle_holonomy_w=w_cycle,
        frustrated_detected=(w_cycle < -1e-15),
        corr_matrix_4x4=R,
    )


@dataclass(frozen=True)
class QuartetBulkReport:
    """Summary of 4-point tree-bridge, bulk-loop excess, and Z2 frustration across a correlation matrix."""

    n_nodes: int
    n_quartets: int
    mean_bridge_h: float
    median_bridge_h: float
    mean_loop_delta: float
    median_loop_delta: float
    loop_to_bridge_ratio: float          # median(delta_loop) / max(median(h_bridge), eps)
    frustrated_quartet_fraction: float   # Fraction of quartets with any negative 4-cycle holonomy
    min_cycle_holonomy: float
    regime: str                          # "tree_ultrametric", "unfrustrated_loop_interior", or "frustrated_loop_interior"

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_nodes": self.n_nodes,
            "n_quartets": self.n_quartets,
            "mean_bridge_h": round(self.mean_bridge_h, 6),
            "median_bridge_h": round(self.median_bridge_h, 6),
            "mean_loop_delta": round(self.mean_loop_delta, 6),
            "median_loop_delta": round(self.median_loop_delta, 6),
            "loop_to_bridge_ratio": round(self.loop_to_bridge_ratio, 6),
            "frustrated_quartet_fraction": round(self.frustrated_quartet_fraction, 6),
            "min_cycle_holonomy": round(self.min_cycle_holonomy, 6),
            "regime": self.regime,
        }


def analyze_quartet_bulk_geometry(
    corr_or_vectors: np.ndarray,
    *,
    is_corr_matrix: bool = False,
    xi: float = 1.0,
    max_quartets: int = 2000,
    seed: int = 0,
    eps: float = 1e-12,
) -> QuartetBulkReport:
    """Measure tree bridge h, Buneman bulk-loop excess delta_loop, and Z2 frustration across quartets.

    Args:
        corr_or_vectors: Either an (N, N) symmetric correlation matrix (if `is_corr_matrix=True`)
            or an (N, D) array of representation vectors (row-normalized cosine correlations).
        xi: Length scale factor in D_uv = -xi * ln |R_uv|.
        max_quartets: Maximum number of 4-node quartets to evaluate (exact enumeration if C(N,4) <= max_quartets,
            otherwise deterministic uniform sampling).
    """
    arr = np.asarray(corr_or_vectors, dtype=np.float64)
    if is_corr_matrix:
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 4:
            raise ValueError("Correlation matrix must be square (N >= 4, N)")
        R = 0.5 * (arr + arr.T)
    else:
        if arr.ndim != 2 or arr.shape[0] < 4:
            raise ValueError("Vectors must have shape (N >= 4, D)")
        centered = arr - np.mean(arr, axis=0, keepdims=True)
        norms = np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), eps)
        U = centered / norms
        R = np.clip(U @ U.T, -1.0, 1.0)

    n = R.shape[0]
    total_possible = math.comb(n, 4)
    quartets: List[Tuple[int, int, int, int]] = []
    if total_possible <= max_quartets:
        for i in range(n):
            for j in range(i + 1, n):
                for k in range(j + 1, n):
                    for l in range(k + 1, n):
                        quartets.append((i, j, k, l))
    else:
        rng = np.random.default_rng(seed)
        seen = set()
        while len(quartets) < max_quartets:
            q = tuple(sorted(int(v) for v in rng.choice(n, size=4, replace=False)))
            if q not in seen:
                seen.add(q)
                quartets.append(q)  # type: ignore[arg-type]

    q_arr = np.asarray(quartets, dtype=np.int64)
    i, j, k, l = q_arr[:, 0], q_arr[:, 1], q_arr[:, 2], q_arr[:, 3]

    rij, rkl = R[i, j], R[k, l]
    rik, rjl = R[i, k], R[j, l]
    ril, rjk = R[i, l], R[j, k]

    A = np.abs(rij * rkl)
    B = np.abs(rik * rjl)
    D = np.abs(ril * rjk)

    P = np.sort(np.stack([A, B, D], axis=1), axis=1)[:, ::-1]  # (Q, 3) descending
    p1 = np.maximum(P[:, 0], eps)
    p2 = np.maximum(P[:, 1], eps)
    p3 = np.maximum(P[:, 2], eps)

    h_vals = 0.5 * float(xi) * np.log(p1 / p2)
    d_vals = 0.5 * float(xi) * np.log(p2 / p3)

    # All three distinct 4-cycle signed holonomies on (i, j, k, l) — every spin appears twice -> 100% flip-invariant!
    w_c1 = rij * rjk * rkl * ril
    w_c2 = rij * rjl * rkl * rik
    w_c3 = rik * rjk * rjl * ril
    min_w_per_q = np.minimum(np.minimum(w_c1, w_c2), w_c3)
    frust_frac = float(np.mean(min_w_per_q < -1e-12))
    min_hol = float(np.min(min_w_per_q))

    mean_h = float(np.mean(h_vals))
    med_h = float(np.median(h_vals))
    mean_d = float(np.mean(d_vals))
    med_d = float(np.median(d_vals))
    ratio = med_d / max(med_h, 1e-12)

    if med_d < 1e-6 and frust_frac < 1e-6:
        regime = "tree_ultrametric"
    elif frust_frac > 0.05:
        regime = "frustrated_loop_interior"
    else:
        regime = "unfrustrated_loop_interior"

    return QuartetBulkReport(
        n_nodes=n,
        n_quartets=len(quartets),
        mean_bridge_h=mean_h,
        median_bridge_h=med_h,
        mean_loop_delta=mean_d,
        median_loop_delta=med_d,
        loop_to_bridge_ratio=ratio,
        frustrated_quartet_fraction=frust_frac,
        min_cycle_holonomy=min_hol,
        regime=regime,
    )


def flattening_ranks_4spin(prob_tensor_2x2x2x2: np.ndarray, tol: float = 1e-10) -> Dict[str, object]:
    """Field-independent 4x4 flattening-rank loop test on a 4-binary-spin joint probability table.

    Arranges the 16 joint probabilities P(s1, s2, s3, s4) into the three 4x4 split matrices
    X = (12|34), Y = (13|24), Z = (14|23). On ANY binary tree (even with arbitrary local magnetic
    fields and arbitrary invertible single-spin readout channels), at least one split has rank <= 2.
    On a 1-loop 4-corner box with nonzero couplings, all three splits have rank >= 3.
    """
    P = np.asarray(prob_tensor_2x2x2x2, dtype=np.float64)
    if P.shape != (2, 2, 2, 2):
        raise ValueError(f"Expected probability tensor of shape (2, 2, 2, 2), got {P.shape}")
    X = P.reshape(4, 4)
    Y = np.transpose(P, (0, 2, 1, 3)).reshape(4, 4)
    Z = np.transpose(P, (0, 3, 1, 2)).reshape(4, 4)
    rx = int(np.linalg.matrix_rank(X, tol=tol))
    ry = int(np.linalg.matrix_rank(Y, tol=tol))
    rz = int(np.linalg.matrix_rank(Z, tol=tol))
    min_r = min(rx, ry, rz)
    det_x = float(np.linalg.det(X))
    det_z = float(np.linalg.det(Z))
    det_ratio = float(-det_z / det_x) if abs(det_x) > tol else float("nan")
    return {
        "ranks": {"12|34": rx, "13|24": ry, "14|23": rz},
        "min_split_rank": min_r,
        "loop_detected_field_independent": bool(min_r >= 3),
        "neg_det_Z_over_det_X": det_ratio,
    }


def _pair_blocks(P):
    # Degree-six pair determinants identify diagonals when H is nonzero.
    eps = np.array([[0.0, 1.0], [-1.0, 0.0]])
    idx = [(0, 0), (0, 1), (1, 1)]
    blocks = {}
    pair_dets: Dict[Tuple[int, int], float] = {}
    for a in range(4):
        for b in range(a + 1, 4):
            others = [m for m in range(4) if m not in (a, b)]
            Pt = np.transpose(P, (a, b, others[0], others[1]))
            T = np.einsum("km,ln,ijkl,abmn->iajb", eps, eps, Pt, Pt)
            Ts = 0.5 * (T + np.swapaxes(T, 0, 1))
            M3 = np.array(
                [[Ts[i1, i2, j1, j2] for (j1, j2) in idx] for (i1, i2) in idx],
                dtype=np.float64,
            )
            blocks[a, b] = M3
            pair_dets[(a, b)] = float(np.linalg.det(M3))

    return blocks, pair_dets


def ising_box_gl2_invariants(prob_tensor_2x2x2x2: np.ndarray, tol: float = 1e-12) -> Dict[str, object]:
    """GL(2)^4 diagnostics (Luque-Thibon ring) on a 4-binary-spin probability tensor.

    Computes relative invariants under arbitrary local magnetic fields and independent
    invertible 2x2 local measurement channels M_1 x M_2 x M_3 x M_4 in GL(2)^4:
      1. Blind cyclic-order recovery: computes the 6 Sym^2 degree-6 pair determinants det(M3_{ab}).
         On a nondegenerate 4-corner Ising box with H != 0, only diagonals vanish,
         recovering the exact cyclic ordering even when all three 4x4 flattenings have full rank 4.
      2. Coupling contrast R1 = -det(Z) / det(X) = [sinh(2Ja)sinh(2Jc) / (sinh(2Jb)sinh(2Jd))]^2
         (evaluated in the recovered cyclic ordering!).
      3. Field-and-channel-proof frustration certificate R2 = H^2 / [16 (sqrt(det Z) + sqrt(-det X))^2]:
         satisfies R2 > 1 strictly for EVERY unfrustrated box (Ja Jb Jc Jd > 0) under arbitrary
         magnetic fields and arbitrary GL(2)^4 channels, so R2 <= 1 is an exact zero-false-positive
         certificate in exact arithmetic. At H=0 all pair determinants vanish and the
         order is withheld. Floating point thresholds are diagnostics, not interval proofs.
    """
    P = np.asarray(prob_tensor_2x2x2x2, dtype=np.float64)
    if P.shape != (2, 2, 2, 2):
        raise ValueError(f"Expected probability tensor of shape (2, 2, 2, 2), got {P.shape}")

    blocks, pair_dets = _pair_blocks(P)

    # Pick the diagonal opposite pair with smallest |det(M3)| and build canonical cyclic order (c0, c1, c2, c3)
    # where (c0, c2) and (c1, c3) are the two diagonals.
    diag_pair = min(pair_dets, key=lambda k: abs(pair_dets[k]))
    other_diag = tuple(m for m in range(4) if m not in diag_pair)
    cyclic_order = (diag_pair[0], other_diag[0], diag_pair[1], other_diag[1])
    Pc = np.transpose(P, cyclic_order)

    # Degree-2 SL(2)^4 invariant H (exact contraction with eps^{\otimes 4})
    H = 0.0
    for i in range(2):
        for j in range(2):
            for k in range(2):
                for l in range(2):
                    sgn = -1.0 if ((i + j + k + l) % 2) else 1.0
                    H += sgn * Pc[i, j, k, l] * Pc[1 - i, 1 - j, 1 - k, 1 - l]

    X = Pc.reshape(4, 4)
    Y = np.transpose(Pc, (0, 2, 1, 3)).reshape(4, 4)
    Z = np.transpose(Pc, (0, 3, 1, 2)).reshape(4, 4)
    dX, dY, dZ = float(np.linalg.det(X)), float(np.linalg.det(Y)), float(np.linalg.det(Z))
    syzygy_err = abs(dX + dZ - dY)

    # Absolute determinants in the tentative cyclic order.
    pos_x = abs(dX)
    pos_z = abs(dZ)
    R1 = (pos_z / pos_x) if pos_x > tol * tol else float("nan")
    denom = 16.0 * (math.sqrt(pos_z) + math.sqrt(pos_x)) ** 2
    R2 = (H * H) / denom if denom > tol * tol else float("nan")

    scale = max(abs(dX), abs(dY), abs(dZ))
    tiny_h = scale > tol**2 and abs(H) <= tol * math.sqrt(scale)
    # A vanishing determinant is informative only when the other four
    # pairs are distinguishable from numerical zero.
    strength = {}
    for key, block in blocks.items():
        sv = np.linalg.svd(block, compute_uv=False)
        strength[key] = sv[-1] / sv[0] if sv[0] else 0.0
    diagonal = {diag_pair, other_diag}
    resolved = (
        not tiny_h
        and scale > tol**2
        and all(v <= tol if k in diagonal else v > tol for k, v in strength.items())
    )
    if not resolved:
        R1 = float("nan")
        R2 = 0.0 if tiny_h else float("nan")
    return {
        "recovered_cyclic_order": cyclic_order if resolved else None,
        "diagonal_pairs": (diag_pair, other_diag) if resolved else None,
        "order_resolved": resolved,
        "H": H,
        "det_X": dX,
        "det_Y": dY,
        "det_Z": dZ,
        "syzygy_error": syzygy_err,
        "coupling_contrast_R1": R1,
        "frustration_invariant_R2": R2,
        "certified_frustrated_field_independent": bool(
            math.isfinite(R2) and R2 < 1.0 - tol
        ),
    }


__all__ = [
    "IsingPlaquetteResult",
    "QuartetBulkReport",
    "analyze_quartet_bulk_geometry",
    "exact_ising_box_quartet",
    "flattening_ranks_4spin",
    "ising_box_gl2_invariants",
    "ising_box_sensor_flux",
]


def ising_box_sensor_flux(
    prob_tensor_2x2x2x2: np.ndarray, tol: float = 1e-12, *, soft_order: bool = False
) -> Dict[str, object]:
    """Infer cycle sign for an exact Ising box with invertible stochastic sensors.

    Requires one independent binary sensor per corner and finite fields, with
    four nonzero finite couplings. Set `soft_order=True` for empirical finite-sample
    tables (selects the opposite-diagonal pairing via smallest normalized 3rd singular
    value s[2]/s[0] instead of requiring exact zero determinant). None means the
    numerical evidence is unresolved. See papers/ising_box/SENSORS.md.
    """
    P = np.asarray(prob_tensor_2x2x2x2, dtype=float)
    if P.shape != (2,) * 4 or not np.isfinite(P).all() or P.min() < 0 or P.sum() <= 0:
        raise ValueError("Expected finite nonnegative 2x2x2x2 probabilities")
    P = P / P.sum()
    blocks, _ = _pair_blocks(P)
    if soft_order:
        splits = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
        scored = []
        for sp_pair in splits:
            ratios = []
            for i, j in sp_pair:
                s = np.linalg.svd(blocks[i, j], compute_uv=False)
                ratios.append(float(s[2] / max(s[0], 1e-30)))
            scored.append((max(ratios), sp_pair))
        scored.sort(key=lambda x: x[0])
        diag_pairs = scored[0][1]
        (a, c), (b, d) = diag_pairs
        order = (a, b, c, d)
    else:
        info = ising_box_gl2_invariants(P, tol)
        order = info["recovered_cyclic_order"]
        if order is None:
            sign = -1 if info["certified_frustrated_field_independent"] else None
            return {"flux": sign, "order": None, "margin": None}
        diag_pairs = info["diagonal_pairs"]

    bases = [None] * 4
    for i, j in diag_pairs:
        left, s, right = np.linalg.svd(blocks[i, j])
        if s[1] <= tol * s[0]:
            return {"flux": None, "order": order, "margin": None}
        for site, kernel in ((i, left[:, -1]), (j, right[-1])):
            a, b, c = kernel
            w, V = np.linalg.eigh([[a, b / 2], [b / 2, c]])
            if not w[0] < 0 < w[1]:
                return {"flux": None, "order": order, "margin": None}
            u, v = (V * np.sqrt(abs(w))).T
            bases[site] = np.array([v + u, v - u])
    T = np.einsum("ai,bj,ck,dl,ijkl->abcd", *bases, P)
    weights = abs(T)
    for i, B in enumerate(bases):
        shape = [1] * 4
        shape[i] = 2
        weights = weights * abs(np.linalg.solve(B.T, np.ones(2))).reshape(shape)
    top = np.unravel_index(weights.argmax(), weights.shape)
    margin = float(np.sort(weights.ravel())[-1] - np.sort(weights.ravel())[-2])
    if margin <= tol * weights.max():
        return {"flux": None, "order": order, "margin": margin}
    T = np.roll(T, top, axis=(0, 1, 2, 3)).transpose(order).ravel()
    A, B, D = T[12] * T[3], T[10] * T[5], T[9] * T[6]
    scale = max(abs(A), abs(B), abs(D))
    sign = (
        None
        if min(abs(A - B), abs(D - B)) <= tol * scale
        else int(np.sign(A - B) * np.sign(D - B))
    )
    return {"flux": sign, "order": order, "margin": margin}

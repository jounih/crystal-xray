"""Unit tests for crystal-xray v0.9.0: 4-point Ising tree bridge, 1-loop excess & Z2 frustration."""

from __future__ import annotations

import math
import numpy as np

from crystal_xray import analyze_quartet_bulk_geometry, exact_ising_box_quartet


def test_exact_ising_tree_limit_and_gauge_invariance():
    # Tree limit (t4 = 0): exact bridge h = -xi * ln|t3|, delta_loop == 0, cycle holonomy > 0!
    xi = 1.5
    t1, t2, t3 = 0.7, -0.6, 0.45
    res_base = exact_ising_box_quartet(t1, t2, t3, 0.0, ext_legs=(0.8, 0.5, 0.9, 0.4), xi=xi)
    expected_h = -xi * math.log(abs(t3))
    assert abs(res_base.tree_bridge_h - expected_h) < 1e-13
    assert abs(res_base.loop_witness_delta) < 1e-14
    assert res_base.frustrated_detected is False
    assert res_base.cycle_holonomy_w > 0.0

    # Arbitrary boundary & bulk Z2 spin flips (including negative external legs!) leave h, delta, W invariant!
    res_flip = exact_ising_box_quartet(-t1, t2, -t3, 0.0, ext_legs=(-0.2, 0.95, -0.3, -0.7), xi=xi)
    assert abs(res_flip.tree_bridge_h - expected_h) < 1e-13
    assert abs(res_flip.loop_witness_delta) < 1e-14
    assert res_flip.frustrated_detected is False


def test_exact_1loop_ferromagnetic_vs_frustrated_pi_flux_box():
    # Unfrustrated symmetric 1-loop box: t1=t2=u, t3=t4=v -> delta_loop = xi * ln((1+u^2)/(2u)) > 0
    u, v = 0.6, 0.5
    res_fm = exact_ising_box_quartet(u, u, v, v, ext_legs=(0.7, 0.8, 0.6, 0.9), xi=1.0)
    expected_delta = math.log((1.0 + u * u) / (2.0 * u))
    assert abs(res_fm.loop_witness_delta - expected_delta) < 1e-13
    assert res_fm.frustrated_detected is False
    assert res_fm.cycle_holonomy_w > 0.0

    # Symmetric frustrated pi-flux box (t4 = -v): diagonal pairing D == 0 identically -> delta_loop = inf & W < 0!
    res_pi = exact_ising_box_quartet(u, u, v, -v, ext_legs=(0.7, 0.8, 0.6, 0.9), xi=1.0)
    assert math.isinf(res_pi.loop_witness_delta)
    assert res_pi.frustrated_detected is True
    assert res_pi.cycle_holonomy_w < -1e-6


def test_quartet_bulk_report_separates_padic_tree_from_loop_and_frustrated_lattices():
    # 1. Exact p-adic Bruhat-Tits T_11 tree correlations on 8 boundary leaves -> delta_loop == 0!
    p = 11
    leaves = [0, p, p**2, 1, 1 + p, 2, 2 + p**3, 3]
    n = len(leaves)
    R_tree = np.ones((n, n), dtype=np.float64)
    for a in range(n):
        for b in range(n):
            if a != b:
                diff = abs(leaves[a] - leaves[b])
                vp = 0
                while diff % p == 0:
                    diff //= p
                    vp += 1
                # Propagator p^(-(2*L - 2*vp)) -> take L = 6 so all |R_ab| <= 1
                R_tree[a, b] = float(p) ** (-(6 - vp))
    rep_tree = analyze_quartet_bulk_geometry(R_tree, is_corr_matrix=True, xi=2.0 / math.log(p))
    assert rep_tree.regime == "tree_ultrametric"
    assert rep_tree.median_loop_delta < 1e-12
    assert rep_tree.frustrated_quartet_fraction == 0.0

    # 2. Frustrated 1-loop box -> regime == "frustrated_loop_interior"
    box_pi = exact_ising_box_quartet(0.65, 0.65, 0.55, -0.45, ext_legs=(0.8, 0.7, 0.9, 0.6))
    rep_pi = analyze_quartet_bulk_geometry(box_pi.corr_matrix_4x4, is_corr_matrix=True)
    assert rep_pi.regime == "frustrated_loop_interior"
    assert rep_pi.frustrated_quartet_fraction == 1.0
    assert rep_pi.median_loop_delta > 0.5


def test_false_unsigned_tree_trap_and_field_independent_flattening_rank():
    from crystal_xray import flattening_ranks_4spin

    # Exact false-tree trap where unsigned |A| == |D| tie (delta_loop ~ 0),
    # yet signed 4-cycle holonomy catches the frustrated loop immediately!
    trap = exact_ising_box_quartet(19 / 44, 1 / 2, -17 / 19, 10 / 11, ext_legs=(1.0, 1.0, 1.0, 1.0))
    assert trap.loop_witness_delta < 1e-12
    assert trap.frustrated_detected is True
    assert trap.cycle_holonomy_w < -1e-3

    # Build exact 16-state Ising probability tensor WITH nonzero local fields on a tree vs a 1-loop box
    def _joint_prob(j_edges: list[tuple[int, int, float]], fields: list[float]) -> np.ndarray:
        # 4 internal spins (0..3), directly visible (external legs preserve rank!)
        P = np.zeros((2, 2, 2, 2), dtype=np.float64)
        for mask in range(16):
            s = [1.0 if ((mask >> i) & 1) else -1.0 for i in range(4)]
            energy = sum(h * si for h, si in zip(fields, s)) + sum(j * s[u] * s[v] for u, v, j in j_edges)
            P[(mask >> 0) & 1, (mask >> 1) & 1, (mask >> 2) & 1, (mask >> 3) & 1] = math.exp(energy)
        return P / np.sum(P)

    fields = [0.35, -0.25, 0.50, -0.40]
    p_tree = _joint_prob([(0, 1, 0.6), (1, 2, 0.5), (2, 3, 0.7)], fields)
    p_box = _joint_prob([(0, 1, 0.6), (1, 2, 0.5), (2, 3, 0.7), (3, 0, 0.4)], fields)

    r_tree = flattening_ranks_4spin(p_tree)
    r_box = flattening_ranks_4spin(p_box)
    assert r_tree["min_split_rank"] == 2
    assert r_tree["loop_detected_field_independent"] is False
    assert r_box["min_split_rank"] >= 3
    assert r_box["loop_detected_field_independent"] is True
    expected_ratio = (math.sinh(1.2) * math.sinh(1.4) / (math.sinh(1.0) * math.sinh(0.8))) ** 2
    assert abs(float(r_box["neg_det_Z_over_det_X"]) - expected_ratio) < 1e-10


def test_complete_gl2_invariant_blind_cyclic_order_and_frustration_certificate():
    from crystal_xray import ising_box_gl2_invariants

    rng = np.random.default_rng(1560)
    fields = [0.6, -0.45, 0.75, -0.35]

    def _box_obs(js, perm, Ms):
        P = np.zeros((2, 2, 2, 2), dtype=np.float64)
        for m in range(16):
            s = [1.0 if ((m >> k) & 1) else -1.0 for k in range(4)]
            e = (
                sum(f * si for f, si in zip(fields, s))
                + js[0] * s[0] * s[1]
                + js[1] * s[1] * s[2]
                + js[2] * s[2] * s[3]
                + js[3] * s[3] * s[0]
            )
            P[(m >> 0) & 1, (m >> 1) & 1, (m >> 2) & 1, (m >> 3) & 1] = math.exp(e)
        P /= P.sum()
        P_perm = np.transpose(P, perm)
        return np.einsum("ai,bj,ck,dl,ijkl->abcd", Ms[0], Ms[1], Ms[2], Ms[3], P_perm)

    Ms = [rng.normal(size=(2, 2)) for _ in range(4)]
    perm = [2, 0, 3, 1]  # Scrambled spin labels!
    # Unfrustrated box -> R2 > 1 strictly + exact blind cyclic-order recovery!
    inv_u = ising_box_gl2_invariants(_box_obs([0.4, 0.55, 0.6, 0.35], perm, Ms))
    assert float(inv_u["frustration_invariant_R2"]) > 1.0
    assert inv_u["certified_frustrated_field_independent"] is False
    # True diagonal pairs in permuted coords: orig (0,2)->(1,0) and orig (1,3)->(3,2)
    diag_set = {tuple(sorted(d)) for d in inv_u["diagonal_pairs"]}  # type: ignore[union-attr]
    assert diag_set == {(0, 1), (2, 3)}

    # Symmetric frustrated box in arbitrary fields + scrambled channels -> R2 == 0 identically!
    inv_f = ising_box_gl2_invariants(_box_obs([0.5, 0.5, 0.5, -0.5], [0, 1, 2, 3], Ms))
    assert float(inv_f["frustration_invariant_R2"]) < 1e-24
    assert inv_f["certified_frustrated_field_independent"] is True
    assert float(inv_f["syzygy_error"]) < 1e-12


def test_soft_order_sensor_flux_handles_finite_sample_collision():
    from crystal_xray import ising_box_sensor_flux

    u, v, w = math.asinh(1.0), math.acosh(7.0), math.acosh(5.0)
    j_pos = [u / 2, u / 2, u / 2, u / 2]
    j_neg = [u / 2, (v + w) / 4, u / 2, (w - v) / 4]
    fields = [0.25, -0.30, 0.20, -0.15]
    sensors = [
        np.array([[0.90, 0.15], [0.10, 0.85]]),
        np.array([[0.88, 0.12], [0.12, 0.88]]),
        np.array([[0.92, 0.18], [0.08, 0.82]]),
        np.array([[0.85, 0.10], [0.15, 0.90]]),
    ]

    def _box(js):
        P = np.zeros((2, 2, 2, 2), dtype=np.float64)
        for m in range(16):
            s = [1.0 if ((m >> k) & 1) else -1.0 for k in range(4)]
            e = (
                sum(f * si for f, si in zip(fields, s))
                + js[0] * s[0] * s[1]
                + js[1] * s[1] * s[2]
                + js[2] * s[2] * s[3]
                + js[3] * s[3] * s[0]
            )
            P[(m >> 0) & 1, (m >> 1) & 1, (m >> 2) & 1, (m >> 3) & 1] = math.exp(e)
        P /= P.sum()
        return np.einsum("ai,bj,ck,dl,ijkl->abcd", *sensors, P)

    rng = np.random.default_rng(1561)
    correct, wrong = 0, 0
    for _ in range(20):
        for true_sgn, P_true in ((1, _box(j_pos)), (-1, _box(j_neg))):
            emp = rng.multinomial(100_000, P_true.ravel()).reshape(2, 2, 2, 2) / 100_000.0
            res = ising_box_sensor_flux(emp, tol=1e-4, soft_order=True)
            if res["flux"] == true_sgn:
                correct += 1
            elif res["flux"] is not None:
                wrong += 1
    assert correct >= 25
    assert wrong == 0

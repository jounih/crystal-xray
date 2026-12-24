"""Unit tests for Alpöge modular Premodule X-Ray, CAT(0) flag cone, Bargmann witness, and ThinCycle splitting."""

from __future__ import annotations

import numpy as np
import pytest

from crystal_xray import (
    RealFiltration,
    alpoge_modular_xray,
    bargmann_cat0_mixedness_witness,
    cat0_flag_distance,
    cat0_flag_inner,
    cat0_flag_sum,
    thincycle_dual_channel_split,
)


def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    xt_y = Xc.T @ Yc
    xt_x = Xc.T @ Xc
    yt_y = Yc.T @ Yc
    num = float(np.sum(xt_y * xt_y))
    den = float(np.sqrt(np.sum(xt_x * xt_x) * np.sum(yt_y * yt_y)))
    return num / max(den, 1e-30)


def test_alpoge_modular_xray_unequal_widths_and_triangle_inequality() -> None:
    rng = np.random.default_rng(42)
    N = 128
    # Build orthonormal token basis (N, 64)
    U, _ = np.linalg.qr(rng.standard_normal((N, 64)))
    s = np.geomspace(1.0, 0.05, 32)
    core = U[:, :32] * s[None, :]

    # Embed core into unequal widths D1 = 80 and D2 = 48 via random isometries
    Q1, _ = np.linalg.qr(rng.standard_normal((80, 32)))
    Q2, _ = np.linalg.qr(rng.standard_normal((48, 32)))
    X = core @ Q1.T
    Y_faithful = core @ Q2.T

    rep_same = alpoge_modular_xray(X, Y_faithful, tau=1e-4)
    assert rep_same.dim_x == 80 and rep_same.dim_y == 48
    assert rep_same.d_mod < 1e-6
    assert rep_same.leak_student_ood < 1e-11
    assert rep_same.miss_teacher_core < 1e-11

    # Triangle inequality across three unequal-width representations (80, 48, 60)
    Z1 = rng.standard_normal((N, 80))
    Z2 = rng.standard_normal((N, 48))
    Z3 = rng.standard_normal((N, 60))
    d12 = alpoge_modular_xray(Z1, Z2, tau=1e-3).d_mod
    d23 = alpoge_modular_xray(Z2, Z3, tau=1e-3).d_mod
    d13 = alpoge_modular_xray(Z1, Z3, tau=1e-3).d_mod
    assert d13 <= d12 + d23 + 1e-12
    assert d12 <= d13 + d23 + 1e-12
    assert d23 <= d12 + d13 + 1e-12


def test_alpoge_modular_xray_cures_25x_sink_blindness_and_separates_collapse_vs_hallucination() -> None:
    rng = np.random.default_rng(7)
    N = 256
    U, _ = np.linalg.qr(rng.standard_normal((N, 64)))
    # 1 giant attention sink at 25x + 32 semantic modes + 16 OOD hallucination directions
    sink = 25.0 * U[:, 0:1]
    sem = U[:, 1:33]
    ood = U[:, 33:49]

    Q_t, _ = np.linalg.qr(rng.standard_normal((80, 33)))
    Q_s_col, _ = np.linalg.qr(rng.standard_normal((48, 1)))
    Q_s_hal, _ = np.linalg.qr(rng.standard_normal((48, 33)))

    teacher = np.hstack([sink, sem]) @ Q_t.T
    student_collapse = sink @ Q_s_col.T
    student_halluc = np.hstack([sink, sem[:, :16], ood]) @ Q_s_hal.T

    # Linear CKA is completely fooled by the 25x attention sink (> 0.9999 for BOTH failures)
    assert _linear_cka(teacher, student_collapse) > 0.999
    assert _linear_cka(teacher, student_halluc) > 0.999

    rep_col = alpoge_modular_xray(teacher, student_collapse, tau=1e-5)
    rep_hal = alpoge_modular_xray(teacher, student_halluc, tau=1e-5)

    # Modular X-Ray catches both loudly and separates Collapse from Hallucination via (Leak, Miss)
    assert rep_col.d_mod > 2.0
    assert rep_col.leak_student_ood < 1e-6
    assert rep_col.miss_teacher_core > 10.0
    assert rep_col.asymmetry_ratio < -0.95

    assert rep_hal.d_mod > 2.0
    assert rep_hal.leak_student_ood > 5.0
    assert rep_hal.miss_teacher_core > 5.0
    assert abs(rep_hal.asymmetry_ratio) < 0.25


def test_cat0_real_filtration_superadditivity_and_cn_inequality() -> None:
    # Alpöge's 3-line strict superadditivity gap in R^2: L1=(1,0), L2=(0,1), L3=(1,1)
    L1 = np.array([[1.0], [0.0]])
    L2 = np.array([[0.0], [1.0]])
    L3 = np.array([[1.0], [1.0]])
    f1 = RealFiltration.indicator(2, L1, 1.0)
    f2 = RealFiltration.indicator(2, L2, 1.0)
    f3 = RealFiltration.indicator(2, L3, 1.0)
    f23 = cat0_flag_sum(f2, f3)

    # <1_L1, 1_L2> = 0, <1_L1, 1_L3> = 0, yet 1_L2 (+) 1_L3 = 1_{R^2} gives <1_L1, 1_L2 (+) 1_L3> = 1!
    assert abs(cat0_flag_inner(f1, f2)) < 1e-12
    assert abs(cat0_flag_inner(f1, f3)) < 1e-12
    assert abs(cat0_flag_inner(f1, f23) - 1.0) < 1e-12

    # CAT(0) CN midpoint inequality on non-commuting 3D flags
    rng = np.random.default_rng(19)
    for _ in range(10):
        v1 = rng.standard_normal((3, 1))
        v2 = rng.standard_normal((3, 1))
        v3 = rng.standard_normal((3, 1))
        x = RealFiltration.indicator(3, v1, 2.0)
        y = RealFiltration.indicator(3, v2, 2.0)
        z = RealFiltration.indicator(3, v3, 2.0)
        # Midpoint m = 0.5 * (x (+) y)
        xy = cat0_flag_sum(x, y)
        m = RealFiltration(
            ambient_dim=xy.ambient_dim,
            thresholds=tuple(0.5 * t for t in xy.thresholds),
            subspaces=xy.subspaces,
        )
        lhs = cat0_flag_distance(z, m) ** 2
        rhs = 0.5 * (cat0_flag_distance(z, x) ** 2 + cat0_flag_distance(z, y) ** 2) - 0.25 * (
            cat0_flag_distance(x, y) ** 2
        )
        assert lhs <= rhs + 1e-10


def test_bargmann_cat0_mixedness_witness_lipschitz_stability() -> None:
    rng = np.random.default_rng(11)
    d = 4
    n = 12
    # Pure anchor rho0 = |psi><psi| -> Bargmann skew matrix M_{jk} = Im Tr(rho0 rho_j rho_k) has rank <= 2(d-1) = 6
    A = rng.standard_normal((n, 2 * (d - 1)))
    J = np.kron(np.eye(d - 1), np.array([[0.0, 1.0], [-1.0, 0.0]]))
    M_pure = A @ J @ A.T

    rep_pure = bargmann_cat0_mixedness_witness(M_pure, d=d)
    assert rep_pure.pure_rank_ceiling == 6
    assert rep_pure.tail_energy_ratio < 1e-14
    assert not rep_pure.mixedness_certified

    # Tiny perturbation should track quadratically (not explode discontinuously like raw rank)
    R = rng.standard_normal((n, n))
    R = 0.5 * (R - R.T)
    R = R / np.linalg.norm(R) * np.linalg.norm(M_pure)
    rep_small = bargmann_cat0_mixedness_witness(M_pure + 1e-4 * R, d=d, noise_floor=1e-6)
    rep_med = bargmann_cat0_mixedness_witness(M_pure + 1e-2 * R, d=d, noise_floor=1e-6)
    assert not rep_small.mixedness_certified
    assert rep_med.mixedness_certified
    assert rep_small.cat0_filtration_defect < 1e-3
    assert rep_med.cat0_filtration_defect > 10.0 * rep_small.cat0_filtration_defect


def test_thincycle_dual_channel_split_rvb_vs_crossing_wire() -> None:
    # 1. Anderson 2D RVB dimer plaquette (D = 8): single-cut rank = 64, dual-channel budget = 1 + 1 = 2!
    D = 8
    I = np.eye(D, dtype=np.float64)
    T_rvb = np.einsum("ij,kl->ijkl", I, I) + np.einsum("il,jk->ijkl", I, I)
    rep_rvb = thincycle_dual_channel_split(T_rvb, k_horiz=1, k_vert=1, max_iter=40)
    assert rep_rvb.rel_error < 1e-12
    assert rep_rvb.single_cut_horiz_error > 0.60
    assert rep_rvb.single_cut_vert_error > 0.60

    # 2. Honest #P barrier: crossing identity wires delta_{02} delta_{13} cannot compress into ThinCycle(1,1)
    T_cross = np.einsum("ik,jl->ijkl", I, I)
    rep_cross = thincycle_dual_channel_split(T_cross, k_horiz=1, k_vert=1, max_iter=30)
    assert rep_cross.rel_error > 0.90


def test_alpoge_modular_distill_loss_beats_cka_under_25x_attention_sink() -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from crystal_xray import alpoge_modular_distill_loss

    torch.manual_seed(42)
    N_tr, N_te, D_in, D_t, D_s, n_cls = 384, 192, 32, 64, 40, 8
    X_tr = torch.randn(N_tr, D_in)
    X_te = torch.randn(N_te, D_in)
    W_sem = torch.linalg.qr(torch.randn(D_in, 24)).Q
    W_sink = torch.randn(D_in, 1)
    W_sink = W_sink / W_sink.norm()
    Q_t = torch.linalg.qr(torch.randn(D_t, 25)).Q

    def _teacher(X: torch.Tensor) -> torch.Tensor:
        return torch.cat([25.0 * (X @ W_sink + 1.5), torch.tanh(X @ W_sem)], dim=-1) @ Q_t.T

    H_tr_t, H_te_t = _teacher(X_tr), _teacher(X_te)
    W_cls = torch.randn(24, n_cls)
    y_tr = (torch.tanh(X_tr @ W_sem) @ W_cls).argmax(dim=-1)
    y_te = (torch.tanh(X_te @ W_sem) @ W_cls).argmax(dim=-1)

    def _cka_loss(Ht: torch.Tensor, Hs: torch.Tensor) -> torch.Tensor:
        Ht_c = Ht - Ht.mean(0, keepdim=True)
        Hs_c = Hs - Hs.mean(0, keepdim=True)
        xy = Ht_c.T @ Hs_c
        xx = Ht_c.T @ Ht_c
        yy = Hs_c.T @ Hs_c
        return 1.0 - (xy * xy).sum() / (torch.sqrt((xx * xx).sum() * (yy * yy).sum()) + 1e-12)

    def _probe_acc(Htr: torch.Tensor, Hte: torch.Tensor) -> float:
        A_tr = torch.cat([Htr, torch.ones(len(Htr), 1)], dim=-1)
        A_te = torch.cat([Hte, torch.ones(len(Hte), 1)], dim=-1)
        Y = F.one_hot(y_tr, n_cls).float()
        W = torch.linalg.solve(A_tr.T @ A_tr + 1e-2 * torch.eye(A_tr.shape[1]), A_tr.T @ Y)
        return float(((A_te @ W).argmax(dim=-1) == y_te).float().mean().item())

    accs = {}
    for key, fn in [("cka", _cka_loss), ("alpoge", lambda Ht, Hs: alpoge_modular_distill_loss(Ht, Hs, tau=1e-5))]:
        torch.manual_seed(99)
        stud = nn.Sequential(nn.Linear(D_in, 80), nn.GELU(), nn.Linear(80, D_s))
        opt = torch.optim.AdamW(stud.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(180):
            opt.zero_grad()
            fn(H_tr_t, stud(X_tr)).backward()
            opt.step()
        with torch.no_grad():
            accs[key] = _probe_acc(stud(X_tr), stud(X_te))
    assert accs["alpoge"] > accs["cka"] + 0.15


def test_alpoge_modular_distill_loss_cholesky_degenerate_spectrum_and_dual_branch() -> None:
    import torch
    from crystal_xray import alpoge_modular_distill_loss

    # 1. Degenerate identical singular values (where svdvals backward produces NaN): Cholesky stays finite!
    torch.manual_seed(0)
    Q = torch.linalg.qr(torch.randn(48, 24)).Q
    Zt = Q[:, :16].clone()
    Zs = Q[:, :16].clone().requires_grad_(True)
    loss = alpoge_modular_distill_loss(Zt, Zs, tau=1e-4, leak_weight=0.1, miss_weight=0.1)
    assert float(loss.item()) < 1e-6
    loss.backward()
    assert Zs.grad is not None and torch.isfinite(Zs.grad).all()

    # 2. Wide-matrix dual branch (D > N): exact match against SVD formula and finite gradients
    Zt_wide = torch.randn(16, 48)
    Zs_wide = torch.randn(16, 36, requires_grad=True)
    loss_wide = alpoge_modular_distill_loss(Zt_wide, Zs_wide, tau=1e-3, center=False, normalize_trace=True)
    with torch.no_grad():
        a = Zt_wide.to(torch.float64) / Zt_wide.to(torch.float64).norm()
        b = Zs_wide.detach().to(torch.float64) / Zs_wide.detach().to(torch.float64).norm()
        st = torch.linalg.svdvals(a)
        ss = torch.linalg.svdvals(b)
        sj = torch.linalg.svdvals(torch.cat([a, b], dim=-1))
        ref = float(
            torch.log1p((sj * sj) / 2e-3).sum()
            - 0.5 * torch.log1p((st * st) / 1e-3).sum()
            - 0.5 * torch.log1p((ss * ss) / 1e-3).sum()
        )
    assert abs(float(loss_wide.item()) - ref) < 1e-5
    loss_wide.backward()
    assert Zs_wide.grad is not None and torch.isfinite(Zs_wide.grad).all()


def test_filtration_packing_audit_detects_subsumed_expert_and_packing() -> None:
    from crystal_xray import filtration_packing_audit

    rng = np.random.default_rng(1690)
    N = 96
    # Build 4 views with finite alphabet of 4 rank-3 blocks; plus an unequal-width superset expert
    views = [[rng.standard_normal((N, 3)) for _ in range(4)] for _ in range(4)]
    tuples = [(i % 4, (i // 4) % 4, (i + i // 4) % 4, (i * 3 + 1) % 4) for i in range(8)]
    experts = [np.hstack([views[v][t[v]] for v in range(4)]) for t in tuples]
    # Expert 8 is a strictly wider superset covering Expert 0 plus 6 extra orthogonal modes
    extra = rng.standard_normal((N, 6)) * 0.25
    experts.append(np.hstack([experts[0], extra]))
    names = [f"exp_{i}" for i in range(8)] + ["superset_of_0"]

    rep = filtration_packing_audit(experts, names=names, tau=1e-2)
    assert rep.d_mod_matrix.shape == (9, 9)
    assert np.allclose(rep.d_mod_matrix, rep.d_mod_matrix.T, atol=1e-12)
    assert np.allclose(np.diag(rep.d_mod_matrix), 0.0, atol=1e-12)
    # Closest pair MUST be (exp_0, superset_of_0), and exp_0 must be strongly subsumed by superset_of_0
    assert set(rep.closest_pair) == {0, 8}
    assert rep.packing_contraction_ratio > 3.0
    assert rep.miss_matrix[0, 8] < rep.miss_matrix[8, 0]
    assert rep.most_subsumed_pair == (0, 8)


def test_alpoge_premodule_continual_loss_pins_task_a_under_50x_sink() -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from crystal_xray import alpoge_premodule_continual_loss

    torch.manual_seed(123)
    N, D_in, D_h = 256, 24, 48
    X_A, X_A_te = torch.randn(N, D_in), torch.randn(160, D_in)
    X_B, X_B_te = torch.randn(N, D_in), torch.randn(160, D_in)
    W_A, W_B = torch.randn(D_in, 8), torch.randn(D_in, 8)
    y_A, y_A_te = (X_A @ W_A).argmax(-1), (X_A_te @ W_A).argmax(-1)
    y_B, y_B_te = (X_B @ W_B).argmax(-1), (X_B_te @ W_B).argmax(-1)
    sink_dir = torch.randn(D_in, 1)
    sink_dir /= sink_dir.norm()

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.Sequential(nn.Linear(D_in, 80), nn.GELU(), nn.Linear(80, D_h))
            self.head_A = nn.Linear(D_h, 8)
            self.head_B = nn.Linear(D_h, 8)

        def feat(self, x: torch.Tensor) -> torch.Tensor:
            h = self.enc(x)
            return torch.cat([h[:, :1] + 50.0 * (x @ sink_dir), h[:, 1:]], dim=-1)

    base = Net()
    opt = torch.optim.AdamW(base.parameters(), lr=3e-3)
    for _ in range(150):
        opt.zero_grad()
        F.cross_entropy(base.head_A(base.feat(X_A)), y_A).backward()
        opt.step()
    with torch.no_grad():
        H_A_t = base.feat(X_A).detach()

    # Freeze head_A while adapting to Task B: compare Naive, LwF MSE, and Bandpass Premodule CL
    res = {}
    for mode in ["naive", "lwf_mse", "premodule_cl"]:
        m = Net()
        m.load_state_dict(base.state_dict())
        for p in m.head_A.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-3)
        for _ in range(160):
            opt.zero_grad()
            loss = F.cross_entropy(m.head_B(m.feat(X_B)), y_B)
            if mode == "lwf_mse":
                loss = loss + 1.0 * F.mse_loss(m.feat(X_A), H_A_t)
            elif mode == "premodule_cl":
                loss = loss + 2.0 * alpoge_premodule_continual_loss(H_A_t, m.feat(X_A), tau_bulk=1.0)
            loss.backward()
            opt.step()
        with torch.no_grad():
            acc_a = float((m.head_A(m.feat(X_A_te)).argmax(-1) == y_A_te).float().mean().item())
            acc_b = float((m.head_B(m.feat(X_B_te)).argmax(-1) == y_B_te).float().mean().item())
            res[mode] = (acc_a, acc_b, 0.5 * (acc_a + acc_b))
    assert res["premodule_cl"][0] > res["naive"][0] + 0.15
    assert res["premodule_cl"][1] > res["lwf_mse"][1] + 0.04
    assert res["premodule_cl"][2] > res["naive"][2] + 0.025
    assert res["premodule_cl"][2] > res["lwf_mse"][2] + 0.025


def test_mds_tensor_multiview_score_recovers_100pct_single_view_corruption() -> None:
    from crystal_xray import mds_tensor_multiview_score

    rng = np.random.default_rng(7)
    x = rng.standard_normal((4, 4, 64, 3))
    q = np.linalg.qr(x - x.mean(axis=2, keepdims=True))[0]
    i = np.arange(16)
    xv, yv = i % 4, i // 4
    rotate = np.array([0, 2, 3, 1])
    ids_mds = np.stack((xv, yv, xv ^ yv, xv ^ rotate[yv]))  # GF(4) distance-3 MDS code
    ids_orig = np.stack((xv, yv, (xv + yv) % 4, (3 * xv + 1) % 4))

    def _recovery_rate(ids: np.ndarray) -> int:
        # Build view-wise subspace similarities S[v, a, b] = ||Q_a^T Q_b||_F^2 / 3
        a_mats = q[np.arange(4)[:, None], ids]  # (4, 16, 64, 3)
        hits = 0
        for target in range(16):
            for bad_view in range(4):
                orig_sym = int(ids[bad_view, target])
                for wrong_sym in range(4):
                    if wrong_sym == orig_sym:
                        continue
                    # Corrupted query views: shape (4, 64, 3)
                    query = np.array([q[v, wrong_sym if v == bad_view else ids[v, target]] for v in range(4)])
                    # Similarities against all 16 candidates: shape (4, 16)
                    ov = np.einsum("vni,vcnj->vcij", query, a_mats)
                    sims = np.sum(ov * ov, axis=(-1, -2)) / 3.0
                    scores = mds_tensor_multiview_score(sims, drop_worst=1)
                    # Check strict unique maximum at target
                    top_val = scores[target]
                    other_max = float(np.max(np.delete(scores, target)))
                    if top_val > other_max + 1e-12:
                        hits += 1
        return hits

    orig_hits = _recovery_rate(ids_orig)
    mds_hits = _recovery_rate(ids_mds)
    assert orig_hits == 96   # 96/192 = 50% on redundant assignment
    assert mds_hits == 192   # 192/192 = 100% on MDS-coded assignment!


def test_thincycle_ky_fan_lower_bound_and_restarts() -> None:
    # 1. RVB dimer plaquette (D=8, k=1+1): exact LB = 0.0
    D = 8
    I8 = np.eye(D, dtype=np.float64)
    T_rvb = np.einsum("ij,kl->ijkl", I8, I8) + np.einsum("il,jk->ijkl", I8, I8)
    rep_rvb = thincycle_dual_channel_split(T_rvb, k_horiz=1, k_vert=1, max_iter=40)
    assert rep_rvb.ky_fan_lower_bound < 1e-12
    assert rep_rvb.ky_fan_lower_bound <= rep_rvb.rel_error + 1e-12

    # 2. Crossing identity wires (D=8, k=1+1): exact slice-conditional LB = sqrt((8-2)/8) = sqrt(3/4)!
    T_cross = np.einsum("ik,jl->ijkl", I8, I8)
    rep_cross = thincycle_dual_channel_split(T_cross, k_horiz=1, k_vert=1, max_iter=30)
    assert abs(rep_cross.ky_fan_lower_bound - np.sqrt(6.0 / 8.0)) < 1e-12
    assert rep_cross.ky_fan_lower_bound <= rep_cross.rel_error + 1e-12

    # 3. 3-qutrit diagonal rank-3 slice (D=3, k=1+1): exact LB = sqrt(1/3) = 0.57735...
    I3 = np.eye(3, dtype=np.float64)
    T_clk3 = np.einsum("ik,jl->ijkl", I3, I3)
    rep_clk3 = thincycle_dual_channel_split(T_clk3, k_horiz=1, k_vert=1, max_iter=30, n_restarts=3, seed=7)
    assert abs(rep_clk3.ky_fan_lower_bound - np.sqrt(1.0 / 3.0)) < 1e-12
    assert rep_clk3.ky_fan_lower_bound <= rep_clk3.rel_error + 1e-12

    # 4. Random 4-leg tensor: assumption-free LB ALWAYS <= rel_error, and restarts never worsen rel_error
    rng = np.random.default_rng(1692)
    T_rand = rng.standard_normal((5, 5, 5, 5))
    r0 = thincycle_dual_channel_split(T_rand, k_horiz=1, k_vert=1, max_iter=40, n_restarts=0)
    r4 = thincycle_dual_channel_split(T_rand, k_horiz=1, k_vert=1, max_iter=40, n_restarts=4, seed=42)
    assert r0.ky_fan_lower_bound <= r0.rel_error + 1e-12
    assert r4.ky_fan_lower_bound == pytest.approx(r0.ky_fan_lower_bound, abs=1e-12)
    assert r4.rel_error <= r0.rel_error + 1e-12


def test_bregman_logdet_i_distill_loss_woodbury_parity_and_ood_kill() -> None:
    import torch
    from crystal_xray import bregman_logdet_i_distill_loss, pythagorean_precision_complement_projector

    torch.manual_seed(1698)
    # Test both regimes: d_t <= n (Woodbury branch) and n < d_t (N x N branch)
    for (n, d_t, d_s) in [(128, 64, 32), (48, 96, 24)]:
        zt = torch.randn(n, d_t, dtype=torch.float64)
        zs = torch.randn(n, d_s, dtype=torch.float64, requires_grad=True)
        tau = 1e-3
        loss = bregman_logdet_i_distill_loss(zt, zs, tau=tau)
        loss.backward()
        assert zs.grad is not None and torch.isfinite(zs.grad).all()

        # Brute-force N x N Gaussian KL(N(0, K_s) || N(0, K_t)) reference
        with torch.no_grad():
            zt_c = zt - zt.mean(dim=0, keepdim=True)
            zs_c = zs.detach() - zs.detach().mean(dim=0, keepdim=True)
            zt_c = zt_c / (zt_c.norm() + 1e-12)
            zs_c = zs_c / (zs_c.norm() + 1e-12)
            kt = torch.eye(n, dtype=torch.float64) + (zt_c @ zt_c.T) / tau
            ks = torch.eye(n, dtype=torch.float64) + (zs_c @ zs_c.T) / tau
            ref = 0.5 * (
                torch.trace(torch.linalg.solve(kt, ks))
                - n
                - torch.linalg.slogdet(ks).logabsdet
                + torch.linalg.slogdet(kt).logabsdet
            )
            assert abs(float(loss.item()) - float(ref.item())) < 1e-11

    # Exact zero on rotated identical representation + zero NaN on repeated singular values
    u, _, _ = torch.linalg.svd(torch.randn(64, 16, dtype=torch.float64), full_matrices=False)
    zt_deg = u.clone()  # 16 repeated singular values = 1!
    q_orth, _ = torch.linalg.qr(torch.randn(16, 16, dtype=torch.float64))
    zs_deg = (zt_deg @ q_orth).detach().requires_grad_(True)
    loss_deg = bregman_logdet_i_distill_loss(zt_deg, zs_deg, tau=1e-3)
    loss_deg.backward()
    assert float(loss_deg.item()) < 1e-12
    assert zs_deg.grad is not None and torch.isfinite(zs_deg.grad).all()

    # Exact Bregman-LogDet Pythagorean continual projection onto m-flat M_A
    rng = np.random.default_rng(77)
    d_amb, r_a = 16, 5
    a_mat = rng.standard_normal((d_amb, d_amb))
    b_mat = rng.standard_normal((d_amb, d_amb))
    sig_a = a_mat @ a_mat.T + 0.5 * np.eye(d_amb)
    sig_b = b_mat @ b_mat.T + 0.5 * np.eye(d_amb)
    q_a, _ = np.linalg.qr(rng.standard_normal((d_amb, r_a)))
    rep = pythagorean_precision_complement_projector(sig_a, sig_b, q_a)
    assert rep["pythagorean_residual"] < 1e-11
    assert rep["anchor_block_drift"] < 1e-12
    assert rep["b_ld_anchor_proj"] > 0.0 and rep["b_ld_proj_free"] > 0.0






"""Unit tests for crystal_xray.abstraction (CCGP, Parallelism Score, Shattering Dimensionality)."""

import itertools
import numpy as np

from crystal_xray.abstraction import (
    analyze_abstraction_geometry,
    compute_ccgp,
    compute_parallelism_score,
    compute_shattering_dimensionality,
    scan_layer_abstraction,
)


def _make_three_regimes(seed: int = 7):
    rng = np.random.default_rng(seed)
    factor_bits = np.array(list(itertools.product([0, 1], repeat=3)), dtype=np.int64)
    n_per = 32
    cond_ids = np.repeat(np.arange(8), n_per)
    d = 48

    # Memorizer: 8 random centroids
    X_mem = rng.normal(0.0, 2.5, size=(8, d))[cond_ids] + rng.normal(0.0, 0.3, size=(len(cond_ids), d))

    # Over-collapsed pure linear 3D cube
    Q, _ = np.linalg.qr(rng.normal(size=(d, 3)))
    lin = (2.0 * factor_bits - 1.0) * 3.0
    X_lin = (lin @ Q.T)[cond_ids] + rng.normal(0.0, 0.3, size=(len(cond_ids), d))

    # Curved hippocampal sweet spot (3D factor spine + 4D nonlinear interaction bend)
    Qf, _ = np.linalg.qr(rng.normal(size=(d, 7)))
    b = 2.0 * factor_bits - 1.0
    nl = np.column_stack([b[:, 0] * b[:, 1], b[:, 0] * b[:, 2], b[:, 1] * b[:, 2], b[:, 0] * b[:, 1] * b[:, 2]])
    X_hip = ((b * 3.0) @ Qf[:, :3].T + (nl * 1.15) @ Qf[:, 3:7].T)[cond_ids] + rng.normal(
        0.0, 0.3, size=(len(cond_ids), d)
    )
    return factor_bits, cond_ids, X_mem, X_lin, X_hip


def test_three_regime_separation():
    bits, cids, X_mem, X_lin, X_hip = _make_three_regimes()
    r_mem = analyze_abstraction_geometry(X_mem, cids, bits, factor_names=("ctx", "stim", "var"))
    r_lin = analyze_abstraction_geometry(X_lin, cids, bits, factor_names=("ctx", "stim", "var"))
    r_hip = analyze_abstraction_geometry(X_hip, cids, bits, factor_names=("ctx", "stim", "var"))

    assert r_mem.regime == "memorizer_high_dim"
    assert r_mem.shattering_dimensionality > 0.98
    assert r_mem.mean_ccgp < 0.65
    assert abs(r_mem.mean_ps) < 0.25

    assert r_lin.regime == "over_collapsed_linear"
    assert r_lin.mean_ccgp > 0.98
    assert r_lin.mean_ps > 0.95
    assert r_lin.shattering_dimensionality < 0.80

    assert r_hip.regime == "curved_abstract_inference"
    assert r_hip.mean_ccgp > 0.95
    assert r_hip.shattering_dimensionality > 0.98
    assert r_hip.hippocampal_index > 0.90
    assert r_hip.hippocampal_index > r_lin.hippocampal_index > r_mem.hippocampal_index


def test_scan_layer_abstraction_locates_hippocampal_peak():
    bits, cids, X_mem, X_lin, X_hip = _make_three_regimes(seed=11)
    scan = scan_layer_abstraction(
        {"L0_early": X_mem, "L1_linear": X_lin, "L2_hippocampal": X_hip},
        cids,
        bits,
        factor_names=("ctx", "stim", "var"),
    )
    assert scan["peak_abstraction_layer"] == "L2_hippocampal"
    assert scan["peak_hippocampal_index"] > 0.90


def test_exact_primitives_count_and_bounds():
    bits, cids, _, X_lin, X_hip = _make_three_regimes(seed=19)
    sd_mean, sd_min, n_dich = compute_shattering_dimensionality(X_hip, cids, n_conds=8)
    assert n_dich == 35
    assert 0.95 <= sd_min <= sd_mean <= 1.0
    ccgp = compute_ccgp(X_lin, cids, bits, factor_idx=0)
    assert ccgp > 0.98
    centroids = np.stack([X_lin[cids == c].mean(axis=0) for c in range(8)], axis=0)
    ps = compute_parallelism_score(centroids, bits, factor_idx=0)
    assert ps > 0.95

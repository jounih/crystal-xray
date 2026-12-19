"""Unit tests for sink-shaved TPR DISCOVER in crystal-xray."""

from __future__ import annotations

import numpy as np

from crystal_xray import TPRDiscoverModel


def test_tpr_discover_sink_shave_vs_raw_and_local_surgery() -> None:
    rng = np.random.default_rng(123)
    n_roles, n_fillers, d_core, d_noise = 3, 6, 24, 8
    d_total = d_core + d_noise

    # Ground-truth linear TPR in core space + massive rank-1 sink + tiny nuisance tail
    F_true = rng.normal(0.0, 1.0, size=(n_fillers, 6)).astype(np.float32)
    R_true = rng.normal(0.0, 1.0, size=(n_roles, 4)).astype(np.float32)
    M_true = rng.normal(0.0, 0.5, size=(24, d_core)).astype(np.float32)

    sink_dir = rng.normal(0.0, 1.0, size=(d_total,)).astype(np.float32)
    sink_dir /= np.linalg.norm(sink_dir)

    x_ids = rng.integers(0, n_fillers, size=(300, n_roles), dtype=np.int64)
    tpr_core = np.einsum("brf,rk->bfk", F_true[x_ids], R_true).reshape(300, 24) @ M_true
    nuisance = rng.normal(0.0, 1e-4, size=(300, d_noise)).astype(np.float32)
    h_base = np.concatenate([tpr_core, nuisance], axis=1)
    # Remove any component along sink_dir, then inject huge 350x rank-1 sink
    h_base = h_base - np.outer(h_base @ sink_dir, sink_dir)
    sink_amp = 350.0 + rng.normal(0.0, 35.0, size=(300,)).astype(np.float32)
    h = (h_base + np.outer(sink_amp, sink_dir)).astype(np.float32)

    m_raw = TPRDiscoverModel(n_roles, n_fillers, d_total, d_filler=6, d_role=4, preprocess="raw", seed=1)
    rep_raw = m_raw.fit(x_ids, h, steps=220, lr=3e-2)

    m_shave = TPRDiscoverModel(
        n_roles, n_fillers, d_total, d_filler=6, d_role=4, preprocess="sink_shave", sink_ratio_threshold=20.0, seed=1
    )
    rep_shave = m_shave.fit(x_ids, h, steps=220, lr=3e-2)

    assert rep_shave.sink_shaved is True
    assert rep_shave.r2_clean_space > 0.95
    assert rep_shave.r2_clean_space > rep_raw.r2_clean_space + 0.50

    # Local surgical filler swap in role 0 should match ground-truth edited hidden state
    new_f0 = (x_ids[:, 0] + 1) % n_fillers
    h_edit = m_shave.intervene_swap_filler(h, x_ids, role_idx=0, new_filler_ids=new_f0, mode="local")
    x_edit = x_ids.copy()
    x_edit[:, 0] = new_f0
    tpr_edit = np.einsum("brf,rk->bfk", F_true[x_edit], R_true).reshape(300, 24) @ M_true
    h_edit_ref = np.concatenate([tpr_edit, nuisance], axis=1)
    h_edit_ref = h_edit_ref - np.outer(h_edit_ref @ sink_dir, sink_dir) + np.outer(sink_amp, sink_dir)
    rel_err = np.linalg.norm(h_edit - h_edit_ref) / np.linalg.norm(h_edit_ref)
    assert rel_err < 0.02

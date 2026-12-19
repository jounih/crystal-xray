"""McCoy-Smolensky DISCOVER Linearly-Transformed TPR Extractor & Causal Surgery.

Implements the DISCOVER procedure (McCoy, Soulos, Linzen & Smolensky,
arXiv:2608.29530) approximating neural hidden states with a linearly-transformed
Tensor Product Representation (TPR):

    E_TPR(x) = b + M @ vec(sum_{k=1}^R f_{x_k} (x) r_k)

Supports three invertible preprocessing pipelines to compare against rogue
outlier dimensions (Appendix E of arXiv:2608.29530):
  - ``"raw"``: direct MSE fit on unmodified hidden states.
  - ``"zscore"``: per-coordinate standardization ``(h - mu) / sigma`` (Appendix E).
  - ``"sink_shave"``: surgical rank-1 attention-sink projection via
    ``crystal_xray.sinks.shave_attention_sink`` while preserving the natural
    non-sink eigenspectrum and restoring the exact sink component at decode time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .sinks import SinkAuditResult, detect_sinks_and_outliers


@dataclass
class TPRFitReport:
    """Summary metrics from fitting a linearly-transformed TPR via DISCOVER."""

    preprocess: str
    n_roles: int
    n_fillers: int
    d_filler: int
    d_role: int
    hidden_dim: int
    r2_clean_space: float
    r2_original_space: float
    mse_original_space: float
    sink_ratio_before: float
    sink_shaved: bool


class LinearTPR(nn.Module):
    """Linearly-transformed Tensor Product Representation: b + sum_k M(f_{x_k} (x) r_k)."""

    def __init__(
        self,
        n_roles: int,
        n_fillers: int,
        hidden_dim: int,
        d_filler: int = 16,
        d_role: int = 8,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.n_roles = int(n_roles)
        self.n_fillers = int(n_fillers)
        self.hidden_dim = int(hidden_dim)
        self.d_filler = int(d_filler)
        self.d_role = int(d_role)

        gen = torch.Generator().manual_seed(seed)
        self.fillers = nn.Parameter(
            torch.randn(n_fillers, d_filler, generator=gen) * (1.0 / np.sqrt(d_filler))
        )
        self.roles = nn.Parameter(
            torch.randn(n_roles, d_role, generator=gen) * (1.0 / np.sqrt(d_role))
        )
        self.proj = nn.Parameter(
            torch.randn(d_filler * d_role, hidden_dim, generator=gen)
            * (1.0 / np.sqrt(d_filler * d_role))
        )
        self.bias = nn.Parameter(torch.zeros(hidden_dim))

    def forward(self, filler_ids: torch.Tensor) -> torch.Tensor:
        """Compute ``E_TPR`` for ``filler_ids`` of shape ``(B, n_roles)`` -> ``(B, hidden_dim)``."""
        f = self.fillers[filler_ids]  # (B, R, d_F)
        # Outer product per role then sum over roles: (B, d_F, d_R)
        tpr = torch.einsum("brf,rk->bfk", f, self.roles)
        flat = tpr.reshape(filler_ids.shape[0], self.d_filler * self.d_role)
        return flat @ self.proj + self.bias

    @torch.no_grad()
    def filler_role_delta(
        self,
        role_idx: int,
        old_filler_ids: torch.Tensor,
        new_filler_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Exact algebraic delta ``M @ vec((f_new - f_old) (x) r_k)`` for causal filler surgery."""
        df = self.fillers[new_filler_ids] - self.fillers[old_filler_ids]  # (B, d_F)
        rk = self.roles[role_idx]  # (d_R,)
        delta_tpr = torch.einsum("bf,k->bfk", df, rk).reshape(df.shape[0], -1)
        return delta_tpr @ self.proj


class TPRDiscoverModel:
    """Invertible preprocessing wrapper around ``LinearTPR`` for DISCOVER analysis & surgery."""

    def __init__(
        self,
        n_roles: int,
        n_fillers: int,
        hidden_dim: int,
        *,
        d_filler: int = 16,
        d_role: int = 8,
        preprocess: str = "sink_shave",
        sink_ratio_threshold: float = 10.0,
        seed: int = 0,
    ) -> None:
        if preprocess not in ("raw", "zscore", "sink_shave"):
            raise ValueError(f"Unsupported preprocess={preprocess!r}")
        self.preprocess = preprocess
        self.sink_ratio_threshold = float(sink_ratio_threshold)
        self.tpr = LinearTPR(
            n_roles=n_roles,
            n_fillers=n_fillers,
            hidden_dim=hidden_dim,
            d_filler=d_filler,
            d_role=d_role,
            seed=seed,
        )
        # Fitted preprocessing state
        self._mu: Optional[np.ndarray] = None
        self._sigma: Optional[np.ndarray] = None
        self._sink_dir: Optional[np.ndarray] = None
        self._sink_mean_coeff: float = 0.0
        self._sink_audit: Optional[SinkAuditResult] = None

    def _fit_transform(self, h_np: np.ndarray) -> np.ndarray:
        h = np.asarray(h_np, dtype=np.float64)
        self._sink_audit = detect_sinks_and_outliers(
            h, ratio_threshold=self.sink_ratio_threshold, center=False
        )
        if self.preprocess == "raw":
            return h.astype(np.float32)
        if self.preprocess == "zscore":
            self._mu = h.mean(axis=0)
            self._sigma = np.maximum(h.std(axis=0), 1e-6)
            return ((h - self._mu) / self._sigma).astype(np.float32)
        # Surgical rank-1 sink shaving: project out ONLY leading sink axis if triggered
        if self._sink_audit.rank1_sink_detected and self._sink_audit.sink_direction is not None:
            v = self._sink_audit.sink_direction.astype(np.float64)
            self._sink_dir = v
            coeffs = h @ v
            self._sink_mean_coeff = float(coeffs.mean())
            cleaned = h - np.outer(coeffs, v)
            return cleaned.astype(np.float32)
        self._sink_dir = None
        self._sink_mean_coeff = 0.0
        return h.astype(np.float32)

    def _transform(self, h_np: np.ndarray) -> np.ndarray:
        h = np.asarray(h_np, dtype=np.float64)
        if self.preprocess == "raw":
            return h.astype(np.float32)
        if self.preprocess == "zscore":
            assert self._mu is not None and self._sigma is not None
            return ((h - self._mu) / self._sigma).astype(np.float32)
        if self._sink_dir is not None:
            return (h - np.outer(h @ self._sink_dir, self._sink_dir)).astype(np.float32)
        return h.astype(np.float32)

    def _inverse_transform(
        self,
        h_clean: np.ndarray,
        reference_original: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        hc = np.asarray(h_clean, dtype=np.float64)
        if self.preprocess == "raw":
            return hc.astype(np.float32)
        if self.preprocess == "zscore":
            assert self._mu is not None and self._sigma is not None
            return (hc * self._sigma + self._mu).astype(np.float32)
        if self._sink_dir is not None:
            if reference_original is not None:
                coeffs = np.asarray(reference_original, dtype=np.float64) @ self._sink_dir
                return (hc + np.outer(coeffs, self._sink_dir)).astype(np.float32)
            return (hc + self._sink_mean_coeff * self._sink_dir[None, :]).astype(np.float32)
        return hc.astype(np.float32)

    def fit(
        self,
        filler_ids: np.ndarray,
        hidden_states: np.ndarray,
        *,
        steps: int = 350,
        lr: float = 2e-2,
        weight_decay: float = 1e-4,
    ) -> TPRFitReport:
        """Fit the linearly-transformed TPR to ``hidden_states`` in the chosen geometry."""
        h_np = np.asarray(hidden_states, dtype=np.float32)
        h_target = self._fit_transform(h_np)
        x_t = torch.as_tensor(filler_ids, dtype=torch.long)
        y_t = torch.from_numpy(h_target)

        opt = torch.optim.AdamW(self.tpr.parameters(), lr=lr, weight_decay=weight_decay)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            pred = self.tpr(x_t)
            loss = torch.mean((pred - y_t) ** 2)
            loss.backward()
            opt.step()

        with torch.no_grad():
            pred_clean = self.tpr(x_t).numpy()
        pred_orig = self._inverse_transform(pred_clean, reference_original=h_np)

        ss_res_c = float(np.sum((pred_clean - h_target) ** 2))
        ss_tot_c = float(np.sum((h_target - h_target.mean(axis=0)) ** 2))
        r2_clean = 1.0 - ss_res_c / max(ss_tot_c, 1e-12)

        ss_res_o = float(np.sum((pred_orig - h_np) ** 2))
        ss_tot_o = float(np.sum((h_np - h_np.mean(axis=0)) ** 2))
        r2_orig = 1.0 - ss_res_o / max(ss_tot_o, 1e-12)
        mse_orig = float(np.mean((pred_orig - h_np) ** 2))

        assert self._sink_audit is not None
        return TPRFitReport(
            preprocess=self.preprocess,
            n_roles=self.tpr.n_roles,
            n_fillers=self.tpr.n_fillers,
            d_filler=self.tpr.d_filler,
            d_role=self.tpr.d_role,
            hidden_dim=self.tpr.hidden_dim,
            r2_clean_space=r2_clean,
            r2_original_space=r2_orig,
            mse_original_space=mse_orig,
            sink_ratio_before=float(self._sink_audit.sink_ratio),
            sink_shaved=bool(self._sink_dir is not None),
        )

    @torch.no_grad()
    def predict(
        self,
        filler_ids: np.ndarray,
        reference_original: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Generate original-space TPR approximation ``E_TPR(x)`` ready for the frozen decoder."""
        x_t = torch.as_tensor(filler_ids, dtype=torch.long)
        pred_clean = self.tpr(x_t).numpy()
        return self._inverse_transform(pred_clean, reference_original=reference_original)

    @torch.no_grad()
    def intervene_swap_filler(
        self,
        hidden_states: np.ndarray,
        filler_ids: np.ndarray,
        role_idx: int,
        new_filler_ids: np.ndarray,
        mode: str = "local",
    ) -> np.ndarray:
        """Perform causal filler surgery in original hidden-state space.

        - ``"local"``: add exact algebraic delta ``M((f_new - f_old) (x) r_k)`` directly
          to the model's live hidden state ``h``.
        - ``"complete"``: replace ``h`` entirely with ``E_TPR(x_edited)``.
        """
        if mode == "complete":
            edited_ids = np.array(filler_ids, copy=True)
            edited_ids[:, role_idx] = new_filler_ids
            return self.predict(edited_ids, reference_original=hidden_states)

        h_clean = self._transform(hidden_states)
        old_t = torch.as_tensor(filler_ids[:, role_idx], dtype=torch.long)
        new_t = torch.as_tensor(new_filler_ids, dtype=torch.long)
        delta_clean = self.tpr.filler_role_delta(role_idx, old_t, new_t).numpy()
        return self._inverse_transform(h_clean + delta_clean, reference_original=hidden_states)

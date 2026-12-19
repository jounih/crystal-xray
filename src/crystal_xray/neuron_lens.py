"""Goodfire-style "Already Clean" Native Neuron Lens, Contrastive J-Space, and Reversible Surgery.

Discovers natively monosemantic MLP / SwiGLU neurons directly from contrastive activation
batches (Concept A vs. Concept B) with ZERO sparse autoencoder (SAE) training and ZERO
backpropagation, explicitly separating SwiGLU's three active poles:
  - Positive pole (``gate > 0, up > 0 -> act > 0``)
  - Negative pole (``gate > 0, up < 0 -> act < 0``)
  - Double-negative pole (``gate < 0, up < 0 -> silu(gate) * up > 0``)
  - Plus the minor ``gate < 0, up > 0`` tail for exact 100% attribution accounting.

Also computes zero-backprop contrastive functional-spine J-space directions
(``F_A u = lambda (F_B + gamma I) u``) and provides the reversible ``SurgicalIntervention``
PyTorch context manager for safe ablation, clamping, steering, and scaling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

ArrayLike = Union[np.ndarray, Tensor]

REGIME_NAMES: Tuple[str, str, str, str] = (
    "pos_pole",    # gate > 0, up > 0 -> act > 0
    "neg_pole",    # gate > 0, up < 0 -> act < 0
    "double_neg",  # gate < 0, up < 0 -> silu(gate) * up > 0
    "neg_pos",     # gate < 0, up > 0 -> act < 0
)


def _to_tensor_f32(x: ArrayLike, device: Optional[torch.device] = None) -> Tensor:
    if isinstance(x, Tensor):
        t = x.detach().cpu().to(dtype=torch.float32)
    else:
        t = torch.from_numpy(np.asarray(x, dtype=np.float32))
    if device is not None:
        t = t.to(device=device)
    return t


def _gini_1d(values: np.ndarray) -> float:
    x = np.maximum(np.asarray(values, dtype=np.float64).reshape(-1), 0.0)
    n = x.size
    if n <= 1:
        return 0.0
    tot = float(np.sum(x))
    if tot <= 1e-18:
        return 0.0
    xs = np.sort(x)
    idx = np.arange(1, n + 1, dtype=np.float64)
    g = float(np.sum((2.0 * idx - float(n) - 1.0) * xs) / (float(n) * tot))
    return float(np.clip(g, 0.0, 1.0))


def _apply_gate_act(gate: Tensor, act_kind: str = "silu") -> Tensor:
    if act_kind == "silu":
        return F.silu(gate)
    if act_kind == "gelu_tanh":
        return F.gelu(gate, approximate="tanh")
    if act_kind == "gelu":
        return F.gelu(gate, approximate="none")
    raise ValueError(f"Unsupported gated activation kind: {act_kind!r}")


def _infer_down_proj_col_norms(mod: nn.Module) -> Optional[Tensor]:
    """Return per-neuron output column norms ``(D_ff,)`` for Linear or Conv1D down-projection."""
    w = getattr(mod, "weight", None)
    if w is None or not isinstance(w, Tensor) or w.ndim != 2:
        return None
    wf = w.detach().float()
    # Standard nn.Linear has weight shape (d_out, d_ff); HF GPT-2 Conv1D has (d_ff, d_out)
    cname = type(mod).__name__.lower()
    if "conv1d" in cname:
        return wf.norm(dim=1)
    return wf.norm(dim=0)


def _find_lm_head_weight(model: nn.Module) -> Optional[Tensor]:
    for attr in ("lm_head", "head", "embed_out", "output"):
        sub = getattr(model, attr, None)
        if isinstance(sub, nn.Linear) and hasattr(sub, "weight"):
            return sub.weight.detach()
    get_out = getattr(model, "get_output_embeddings", None)
    if callable(get_out):
        emb = get_out()
        if emb is not None and hasattr(emb, "weight"):
            return emb.weight.detach()
    return None


def _resolve_module(model: nn.Module, name: str) -> nn.Module:
    modules = dict(model.named_modules())
    if name in modules:
        return modules[name]
    raise KeyError(f"Module {name!r} not found in model")


def _extract_logits(output: Any) -> Optional[Tensor]:
    if isinstance(output, Tensor):
        return output
    if hasattr(output, "logits") and isinstance(output.logits, Tensor):
        return output.logits
    if isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], Tensor):
        return output[0]
    return None


def _run_model_forward(model: nn.Module, inputs: Any) -> Any:
    if isinstance(inputs, dict):
        return model(**inputs)
    if isinstance(inputs, (tuple, list)) and not isinstance(inputs, Tensor):
        return model(*inputs)
    return model(inputs)


@torch.no_grad()
def compute_fisher_from_topk(
    lm_head_weight: Tensor,
    topk_idx: Tensor,
    topk_vals: Tensor,
    *,
    temperature: float = 1.0,
    max_tokens: int = 2048,
    chunk_tokens: int = 256,
) -> np.ndarray:
    """Zero-backprop Fisher pullback ``F = E[J_{log p}^T diag(p) J_{log p}]`` from Top-K logits."""
    w_cpu = lm_head_weight.detach().to(device="cpu", dtype=torch.float32)
    dim = int(w_cpu.shape[1])
    idx_2d = topk_idx.detach().to(device="cpu", dtype=torch.long).reshape(-1, topk_idx.shape[-1])
    val_2d = topk_vals.detach().to(device="cpu", dtype=torch.float32).reshape(-1, topk_vals.shape[-1])
    n_all = int(idx_2d.shape[0])
    if n_all > max_tokens:
        stride = max(1, n_all // max_tokens)
        idx_2d = idx_2d[::stride][:max_tokens]
        val_2d = val_2d[::stride][:max_tokens]
    n = int(idx_2d.shape[0])
    if n == 0:
        return np.zeros((dim, dim), dtype=np.float64)

    f_mat = torch.zeros((dim, dim), dtype=torch.float64)
    step = max(1, int(chunk_tokens))
    for s in range(0, n, step):
        e = min(s + step, n)
        ic = idx_2d[s:e]
        vc = val_2d[s:e] / float(temperature)
        probs = F.softmax(vc, dim=-1)  # (C, K)
        w_sel = w_cpu[ic]  # (C, K, D)
        w_bar = (probs.unsqueeze(-1) * w_sel).sum(dim=1, keepdim=True)
        centered = (w_sel - w_bar) * torch.sqrt(probs.clamp_min(1e-12)).unsqueeze(-1)
        u = centered.reshape(-1, dim).double()
        f_mat.addmm_(u.T, u, alpha=1.0 / float(n))
    f_np = f_mat.numpy()
    return 0.5 * (f_np + f_np.T)


def compute_contrastive_jspace(
    f_target: ArrayLike,
    f_contrast: ArrayLike,
    *,
    rank: int = 8,
    gamma: Optional[float] = None,
    gamma_rel: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Solve the exact FP64 generalized eigenvalue contrastive J-space problem:
        ``F_target u = lambda (F_contrast + gamma I) u``
    and return an exact Euclidean-orthonormal basis ``U_J`` of shape ``(D, rank)``,
    descending generalized eigenvalues, and SNR diagnostics.
    """
    fm = np.asarray(f_target.detach().cpu().numpy() if isinstance(f_target, Tensor) else f_target, dtype=np.float64)
    ft = np.asarray(f_contrast.detach().cpu().numpy() if isinstance(f_contrast, Tensor) else f_contrast, dtype=np.float64)
    fm = 0.5 * (fm + fm.T)
    ft = 0.5 * (ft + ft.T)
    d = int(fm.shape[0])
    r_eff = max(1, min(int(rank), d))

    tr_m = max(float(np.trace(fm)), 1e-12)
    tr_t = max(float(np.trace(ft)), 1e-12)
    scale_ref = 0.5 * (tr_m + tr_t) / float(max(1, d))
    gamma_eff = float(gamma) if gamma is not None else max(1e-6, float(gamma_rel) * scale_ref)
    eps_tie = max(1e-12, 1e-9 * scale_ref)

    eye_d = np.eye(d, dtype=np.float64)
    a_mat = fm + eps_tie * eye_d
    b_mat = ft + gamma_eff * eye_d

    ev_b, q_b = np.linalg.eigh(b_mat)
    ev_b = np.maximum(ev_b, 1e-15)
    inv_sqrt_b = (q_b * (1.0 / np.sqrt(ev_b))[None, :]) @ q_b.T
    c_mat = inv_sqrt_b @ a_mat @ inv_sqrt_b
    c_mat = 0.5 * (c_mat + c_mat.T)
    gen_evals, v_c = np.linalg.eigh(c_mat)
    gen_evals = np.maximum(gen_evals[::-1], 0.0)
    v_c = v_c[:, ::-1]

    u_raw = inv_sqrt_b @ v_c[:, :r_eff]
    u_orth, _ = np.linalg.qr(u_raw, mode="reduced")

    m_cap = float(np.trace(u_orth.T @ fm @ u_orth)) / tr_m
    t_cap = float(np.trace(u_orth.T @ ft @ u_orth)) / tr_t
    orth_err = float(np.max(np.abs(u_orth.T @ u_orth - np.eye(r_eff))))
    stats = {
        "target_energy_frac": round(m_cap, 5),
        "contrast_energy_frac": round(t_cap, 5),
        "target_to_contrast_ratio": round(m_cap / max(t_cap, 1e-8), 3),
        "orthonormality_max_err": float(f"{orth_err:.2e}"),
        "gamma_used": round(gamma_eff, 8),
    }
    return u_orth, gen_evals, stats


@dataclass
class NeuronLensResult:
    """Goodfire-style native neuron selectivity, sparsity, 3-regime breakdown, and J-spine result."""

    layer_name: str
    d_ff: int
    n_pos_tokens: int
    n_neg_tokens: int
    selectivity: np.ndarray
    specificity: np.ndarray
    activation_sparsity: np.ndarray
    mean_pos_act: np.ndarray
    mean_neg_act: np.ndarray
    gini_selectivity: float
    top_neurons: List[int]
    top_scores: List[float]
    top_specificities: List[float]
    top_pos_over_neg_ratio: float
    regime_mass_pct: Optional[Dict[str, float]] = None
    top_regime_purity: Optional[float] = None
    j_spine_basis: Optional[np.ndarray] = None
    j_spine_stats: Optional[Dict[str, float]] = None
    hook_target: Optional[str] = None
    hook_point: str = "input"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "layer_name": self.layer_name,
            "d_ff": int(self.d_ff),
            "n_pos_tokens": int(self.n_pos_tokens),
            "n_neg_tokens": int(self.n_neg_tokens),
            "gini_selectivity": round(float(self.gini_selectivity), 4),
            "top_neurons": [int(i) for i in self.top_neurons],
            "top_scores": [round(float(v), 5) for v in self.top_scores],
            "top_specificities": [round(float(v), 4) for v in self.top_specificities],
            "top_pos_over_neg_ratio": round(float(self.top_pos_over_neg_ratio), 3),
            "mean_activation_sparsity": round(float(np.mean(self.activation_sparsity)), 4),
            "regime_mass_pct": self.regime_mass_pct,
            "top_regime_purity": (
                round(float(self.top_regime_purity), 4)
                if self.top_regime_purity is not None
                else None
            ),
            "j_spine_stats": self.j_spine_stats,
            "hook_target": self.hook_target,
            "hook_point": self.hook_point,
        }


class GoodfireNeuronLens:
    """Zero-SAE, zero-backprop native MLP/SwiGLU neuron discovery and contrastive J-spine lens."""

    def __init__(self, *, alpha: float = 1.0, active_tol: float = 1e-4, eps: float = 1e-8) -> None:
        self.alpha = float(alpha)
        self.active_tol = float(active_tol)
        self.eps = float(eps)

    @torch.no_grad()
    def analyze_activations(
        self,
        act_a: ArrayLike,
        act_b: ArrayLike,
        *,
        gate_a: Optional[ArrayLike] = None,
        up_a: Optional[ArrayLike] = None,
        gate_b: Optional[ArrayLike] = None,
        up_b: Optional[ArrayLike] = None,
        down_col_norms: Optional[ArrayLike] = None,
        down_weight: Optional[ArrayLike] = None,
        j_spine_basis: Optional[ArrayLike] = None,
        j_spine_stats: Optional[Dict[str, float]] = None,
        top_k: int = 10,
        layer_name: str = "mlp",
        hook_target: Optional[str] = None,
        hook_point: str = "input",
    ) -> NeuronLensResult:
        """Rank native neurons by contrastive selectivity ``S_j = Attr_A(j) - alpha * Attr_B(j)``."""
        xa = _to_tensor_f32(act_a)
        xb = _to_tensor_f32(act_b)
        d_ff = int(xa.shape[-1])
        xa2 = xa.reshape(-1, d_ff)
        xb2 = xb.reshape(-1, d_ff)

        col_w: Optional[Tensor] = None
        if down_weight is not None:
            wd = _to_tensor_f32(down_weight)
            if j_spine_basis is not None:
                uj = _to_tensor_f32(j_spine_basis)
                if wd.shape[0] == uj.shape[0] and wd.shape[1] == d_ff:
                    col_w = (uj.T @ wd).norm(dim=0)
                elif wd.shape[1] == uj.shape[0] and wd.shape[0] == d_ff:
                    col_w = (wd @ uj).norm(dim=1)
            if col_w is None:
                col_w = wd.norm(dim=0) if wd.shape[1] == d_ff else wd.norm(dim=1)
        elif down_col_norms is not None:
            col_w = _to_tensor_f32(down_col_norms).reshape(-1)

        if col_w is not None and col_w.numel() == d_ff:
            attr_a_mat = xa2.abs() * col_w.view(1, d_ff)
            attr_b_mat = xb2.abs() * col_w.view(1, d_ff)
        else:
            attr_a_mat = xa2.abs()
            attr_b_mat = xb2.abs()

        attr_a = attr_a_mat.mean(dim=0, dtype=torch.float64).numpy()
        attr_b = attr_b_mat.mean(dim=0, dtype=torch.float64).numpy()
        mean_pos = xa2.mean(dim=0, dtype=torch.float64).numpy()
        mean_neg = xb2.mean(dim=0, dtype=torch.float64).numpy()

        # Activation sparsity across the combined batch (fraction of near-zero firings)
        combined_abs = torch.cat([xa2.abs(), xb2.abs()], dim=0)
        sparsity = (combined_abs <= self.active_tol).float().mean(dim=0).numpy().astype(np.float64)

        selectivity = attr_a - self.alpha * attr_b
        specificity = attr_a / (attr_a + attr_b + self.eps)

        k_eff = max(1, min(int(top_k), d_ff))
        order = np.argsort(selectivity)[::-1]
        top_idx = order[:k_eff]

        top_ratio = float(
            np.mean(attr_a[top_idx]) / max(float(np.mean(attr_b[top_idx])), self.eps)
        )

        regime_mass_pct: Optional[Dict[str, float]] = None
        top_purity: Optional[float] = None
        if gate_a is not None and up_a is not None:
            ga = _to_tensor_f32(gate_a).reshape(-1, d_ff)
            ua = _to_tensor_f32(up_a).reshape(-1, d_ff)
            g_pos = ga > 0.0
            u_pos = ua > 0.0
            masks = (
                g_pos & u_pos,
                g_pos & (~u_pos),
                (~g_pos) & (~u_pos),  # Goodfire double-negative pole!
                (~g_pos) & u_pos,
            )
            reg_m = np.stack(
                [
                    torch.where(m, attr_a_mat, torch.zeros_like(attr_a_mat))
                    .mean(dim=0, dtype=torch.float64)
                    .numpy()
                    for m in masks
                ],
                axis=0,
            )  # (4, D_ff)
            totals = np.sum(reg_m, axis=1)
            tot_sum = max(float(np.sum(totals)), 1e-18)
            regime_mass_pct = {
                name: round(100.0 * float(totals[i]) / tot_sum, 2)
                for i, name in enumerate(REGIME_NAMES)
            }
            purity = np.max(reg_m, axis=0) / (attr_a + self.eps)
            top_purity = float(np.mean(purity[top_idx]))
            _ = gate_b, up_b

        uj_np: Optional[np.ndarray] = None
        if j_spine_basis is not None:
            uj_np = (
                j_spine_basis.detach().cpu().numpy().astype(np.float64)
                if isinstance(j_spine_basis, Tensor)
                else np.asarray(j_spine_basis, dtype=np.float64)
            )

        return NeuronLensResult(
            layer_name=layer_name,
            d_ff=d_ff,
            n_pos_tokens=int(xa2.shape[0]),
            n_neg_tokens=int(xb2.shape[0]),
            selectivity=selectivity,
            specificity=specificity,
            activation_sparsity=sparsity,
            mean_pos_act=mean_pos,
            mean_neg_act=mean_neg,
            gini_selectivity=_gini_1d(np.maximum(selectivity, 0.0)),
            top_neurons=[int(i) for i in top_idx.tolist()],
            top_scores=[float(selectivity[i]) for i in top_idx.tolist()],
            top_specificities=[float(specificity[i]) for i in top_idx.tolist()],
            top_pos_over_neg_ratio=top_ratio,
            regime_mass_pct=regime_mass_pct,
            top_regime_purity=top_purity,
            j_spine_basis=uj_np,
            j_spine_stats=j_spine_stats,
            hook_target=hook_target,
            hook_point=hook_point,
        )

    @staticmethod
    def find_mlp_hook_spec(
        model: nn.Module,
        target_layer: Optional[str] = None,
    ) -> Tuple[str, str, Optional[str], Optional[str], Optional[str]]:
        """Locate ``(display_name, hook_module_name, hook_point, gate_mod, up_mod)`` for an MLP."""
        named = dict(model.named_modules())

        def _inspect_mlp(prefix: str, mod: nn.Module) -> Optional[Tuple[str, str, str, Optional[str], Optional[str]]]:
            if hasattr(mod, "down_proj"):
                dp = f"{prefix}.down_proj" if prefix else "down_proj"
                gp = f"{prefix}.gate_proj" if hasattr(mod, "gate_proj") else None
                up = f"{prefix}.up_proj" if hasattr(mod, "up_proj") else None
                return prefix, dp, "input", gp, up
            if hasattr(mod, "c_proj") and hasattr(mod, "c_fc"):
                cp = f"{prefix}.c_proj" if prefix else "c_proj"
                return prefix, cp, "input", None, None
            if hasattr(mod, "w2") and hasattr(mod, "w1"):
                w2 = f"{prefix}.w2" if prefix else "w2"
                w1 = f"{prefix}.w1"
                w3 = f"{prefix}.w3" if hasattr(mod, "w3") else None
                return prefix, w2, "input", w1, w3
            if hasattr(mod, "fc2") and hasattr(mod, "fc1"):
                fc2 = f"{prefix}.fc2" if prefix else "fc2"
                return prefix, fc2, "input", None, None
            if hasattr(mod, "linear2") and hasattr(mod, "linear1"):
                l2 = f"{prefix}.linear2" if prefix else "linear2"
                return prefix, l2, "input", None, None
            # BERT / RoBERTa / BGE block with .intermediate and .output.dense
            if hasattr(mod, "intermediate") and hasattr(mod, "output") and hasattr(mod.output, "dense"):
                od = f"{prefix}.output.dense" if prefix else "output.dense"
                return f"{prefix}.mlp" if prefix else "mlp", od, "input", None, None
            return None

        if target_layer is not None:
            if target_layer not in named:
                raise KeyError(f"target_layer {target_layer!r} not found in model")
            mod = named[target_layer]
            spec = _inspect_mlp(target_layer, mod)
            if spec is not None:
                return spec
            # Check child .mlp
            if hasattr(mod, "mlp"):
                mlp_name = f"{target_layer}.mlp" if target_layer else "mlp"
                spec = _inspect_mlp(mlp_name, mod.mlp)
                if spec is not None:
                    return spec
            # Direct module fallback (hook its output)
            return target_layer, target_layer, "output", None, None

        # Auto-discover all MLP blocks and pick the middle-late layer (~2/3 depth)
        candidates: List[Tuple[str, str, str, Optional[str], Optional[str]]] = []
        for name, mod in model.named_modules():
            spec = _inspect_mlp(name, mod)
            if spec is not None:
                candidates.append(spec)
        if candidates:
            return candidates[len(candidates) // 2]

        # Fallback: pick middle nn.Linear with largest out_features
        linears = [
            (n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)
        ]
        if not linears:
            raise ValueError("Could not locate any MLP or Linear module in model")
        pick = linears[len(linears) // 2][0]
        return pick, pick, "output", None, None

    @torch.no_grad()
    def fit_model(
        self,
        model: nn.Module,
        inputs_a: Any,
        inputs_b: Any,
        *,
        target_layer: Optional[str] = None,
        top_k: int = 10,
        compute_j_spine: bool = True,
        j_spine_rank: int = 8,
        topk_logits: int = 32,
    ) -> NeuronLensResult:
        """Run contrastive forward passes (Concept A vs Concept B) and isolate native clean neurons.

        Strictly removes all temporary forward hooks in a ``finally`` block.
        """
        disp_name, hook_mod_name, hook_point, gate_name, up_name = self.find_mlp_hook_spec(
            model, target_layer=target_layer
        )
        named = dict(model.named_modules())
        hook_mod = named[hook_mod_name]
        down_col_norms = _infer_down_proj_col_norms(hook_mod) if hook_point == "input" else None
        down_w = getattr(hook_mod, "weight", None) if hook_point == "input" else None

        was_training = model.training
        model.eval()

        def _collect(inp: Any) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
            buf_act: List[Tensor] = []
            buf_gate: List[Tensor] = []
            buf_up: List[Tensor] = []
            handles: List[Any] = []
            try:
                if hook_point == "input":
                    def _pre_hook(_m: nn.Module, args: Tuple[Any, ...]) -> None:
                        if args and isinstance(args[0], Tensor):
                            buf_act.append(args[0].detach().to(device="cpu", dtype=torch.float32))
                    handles.append(hook_mod.register_forward_pre_hook(_pre_hook))
                else:
                    def _fwd_hook(_m: nn.Module, _i: Any, out: Any) -> None:
                        t = out[0] if isinstance(out, (tuple, list)) else out
                        if isinstance(t, Tensor):
                            buf_act.append(t.detach().to(device="cpu", dtype=torch.float32))
                    handles.append(hook_mod.register_forward_hook(_fwd_hook))

                if gate_name is not None and gate_name in named:
                    def _g_hook(_m: nn.Module, _i: Any, out: Any) -> None:
                        t = out[0] if isinstance(out, (tuple, list)) else out
                        if isinstance(t, Tensor):
                            buf_gate.append(t.detach().to(device="cpu", dtype=torch.float32))
                    handles.append(named[gate_name].register_forward_hook(_g_hook))

                if up_name is not None and up_name in named:
                    def _u_hook(_m: nn.Module, _i: Any, out: Any) -> None:
                        t = out[0] if isinstance(out, (tuple, list)) else out
                        if isinstance(t, Tensor):
                            buf_up.append(t.detach().to(device="cpu", dtype=torch.float32))
                    handles.append(named[up_name].register_forward_hook(_u_hook))

                out = _run_model_forward(model, inp)
                logits = _extract_logits(out)
            finally:
                for h in handles:
                    h.remove()

            if not buf_act:
                raise RuntimeError(f"Hook on {hook_mod_name!r} captured no activations")
            act = torch.cat([t.reshape(-1, t.shape[-1]) for t in buf_act], dim=0)
            g = torch.cat([t.reshape(-1, t.shape[-1]) for t in buf_gate], dim=0) if buf_gate else None
            u = torch.cat([t.reshape(-1, t.shape[-1]) for t in buf_up], dim=0) if buf_up else None
            return act, g, u, logits

        try:
            act_a, gate_a, up_a, logits_a = _collect(inputs_a)
            act_b, gate_b, up_b, logits_b = _collect(inputs_b)
        finally:
            if was_training:
                model.train()

        j_basis: Optional[np.ndarray] = None
        j_stats: Optional[Dict[str, float]] = None
        if compute_j_spine:
            lm_w = _find_lm_head_weight(model)
            if (
                lm_w is not None
                and logits_a is not None
                and logits_b is not None
                and logits_a.shape[-1] == lm_w.shape[0]
                and logits_b.shape[-1] == lm_w.shape[0]
            ):
                k_top = max(2, min(int(topk_logits), int(lm_w.shape[0])))
                va, ia = torch.topk(logits_a.detach().float(), k=k_top, dim=-1)
                vb, ib = torch.topk(logits_b.detach().float(), k=k_top, dim=-1)
                f_a = compute_fisher_from_topk(lm_w, ia, va)
                f_b = compute_fisher_from_topk(lm_w, ib, vb)
                j_basis, _, j_stats = compute_contrastive_jspace(f_a, f_b, rank=j_spine_rank)

        return self.analyze_activations(
            act_a,
            act_b,
            gate_a=gate_a,
            up_a=up_a,
            gate_b=gate_b,
            up_b=up_b,
            down_col_norms=down_col_norms,
            down_weight=down_w,
            j_spine_basis=j_basis,
            j_spine_stats=j_stats,
            top_k=top_k,
            layer_name=disp_name,
            hook_target=hook_mod_name,
            hook_point=hook_point,
        )


@dataclass
class SurgeryMetrics:
    """Exact logit and distribution shift metrics induced by a reversible neuron intervention."""

    max_abs_logit_diff: float
    mean_abs_logit_diff: float
    kl_divergence: float
    js_divergence: float
    top1_flip_rate: float
    target_logit_delta: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_abs_logit_diff": round(float(self.max_abs_logit_diff), 6),
            "mean_abs_logit_diff": round(float(self.mean_abs_logit_diff), 6),
            "kl_divergence": round(float(self.kl_divergence), 6),
            "js_divergence": round(float(self.js_divergence), 6),
            "top1_flip_rate": round(float(self.top1_flip_rate), 4),
            "target_logit_delta": (
                round(float(self.target_logit_delta), 6)
                if self.target_logit_delta is not None
                else None
            ),
        }


class SurgicalIntervention:
    """Safe, strictly reversible PyTorch forward-hook context manager for native neuron surgery.

    Supported modes:
      - ``"ablate"``: zero out selected neuron channels.
      - ``"clamp"``: set selected neuron channels to exact constant ``value``.
      - ``"steer"`` / ``"add"``: add ``value`` to selected neuron channels.
      - ``"scale"``: multiply selected neuron channels by ``value``.

    Guarantees complete hook removal on ``__exit__`` (even on exception), leaving the model
    bit-identical to baseline with zero residual hooks.
    """

    def __init__(
        self,
        model: nn.Module,
        layer_name: str,
        neuron_indices: Sequence[int],
        *,
        mode: str = "ablate",
        value: float = 0.0,
        hook_point: str = "input",
    ) -> None:
        if mode not in ("ablate", "clamp", "steer", "add", "scale"):
            raise ValueError(
                f"Unsupported surgery mode={mode!r}; expected ablate, clamp, steer, add, or scale"
            )
        if hook_point not in ("input", "output"):
            raise ValueError(f"hook_point must be 'input' or 'output', got {hook_point!r}")
        self.model = model
        self.layer_name = str(layer_name)
        self.neuron_indices = [int(i) for i in neuron_indices]
        self.mode = str(mode)
        self.value = float(value)
        self.hook_point = str(hook_point)
        self._handle: Optional[Any] = None
        self.interventions_applied: int = 0

    def _apply_edit(self, tensor: Tensor) -> Tensor:
        if not self.neuron_indices:
            return tensor
        out = tensor.clone()
        idx = torch.tensor(self.neuron_indices, device=out.device, dtype=torch.long)
        if self.mode == "ablate":
            out.index_fill_(-1, idx, 0.0)
        elif self.mode == "clamp":
            out.index_fill_(-1, idx, self.value)
        elif self.mode in ("steer", "add"):
            delta = torch.zeros_like(out)
            delta.index_fill_(-1, idx, self.value)
            out = out + delta
        elif self.mode == "scale":
            selected = out.index_select(-1, idx) * self.value
            out.index_copy_(-1, idx, selected)
        self.interventions_applied += 1
        return out

    def __enter__(self) -> "SurgicalIntervention":
        mod = _resolve_module(self.model, self.layer_name)
        if self.hook_point == "input":
            def _pre_hook(_m: nn.Module, args: Tuple[Any, ...]) -> Optional[Tuple[Any, ...]]:
                if not args or not isinstance(args[0], Tensor):
                    return None
                edited = self._apply_edit(args[0])
                return (edited, *args[1:])
            self._handle = mod.register_forward_pre_hook(_pre_hook)
        else:
            def _fwd_hook(_m: nn.Module, _inp: Any, output: Any) -> Any:
                if isinstance(output, Tensor):
                    return self._apply_edit(output)
                if isinstance(output, tuple) and len(output) > 0 and isinstance(output[0], Tensor):
                    return (self._apply_edit(output[0]), *output[1:])
                return output
            self._handle = mod.register_forward_hook(_fwd_hook)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    @staticmethod
    @torch.no_grad()
    def measure_shift(
        baseline_logits: Tensor,
        intervened_logits: Tensor,
        *,
        target_token_id: Optional[int] = None,
    ) -> SurgeryMetrics:
        """Measure exact logit diff, KL/JS divergence, and top-1 flip rate."""
        b = baseline_logits.detach().float()
        i = intervened_logits.detach().float()
        diff = (i - b).abs()
        max_diff = float(diff.max().item())
        mean_diff = float(diff.mean().item())

        p = F.softmax(b, dim=-1).clamp_min(1e-12)
        q = F.softmax(i, dim=-1).clamp_min(1e-12)
        kl = float((p * (torch.log(p) - torch.log(q))).sum(dim=-1).mean().item())
        m = 0.5 * (p + q)
        js = float(
            0.5 * (p * (torch.log(p) - torch.log(m))).sum(dim=-1).mean().item()
            + 0.5 * (q * (torch.log(q) - torch.log(m))).sum(dim=-1).mean().item()
        )
        top1_b = b.argmax(dim=-1)
        top1_i = i.argmax(dim=-1)
        flip = float((top1_b != top1_i).float().mean().item())

        tgt_delta: Optional[float] = None
        if target_token_id is not None:
            tid = int(target_token_id)
            tgt_delta = float((i[..., tid] - b[..., tid]).mean().item())

        return SurgeryMetrics(
            max_abs_logit_diff=max_diff,
            mean_abs_logit_diff=mean_diff,
            kl_divergence=max(0.0, kl),
            js_divergence=max(0.0, js),
            top1_flip_rate=flip,
            target_logit_delta=tgt_delta,
        )


__all__ = [
    "GoodfireNeuronLens",
    "NeuronLensResult",
    "REGIME_NAMES",
    "SurgeryMetrics",
    "SurgicalIntervention",
    "compute_contrastive_jspace",
    "compute_fisher_from_topk",
]

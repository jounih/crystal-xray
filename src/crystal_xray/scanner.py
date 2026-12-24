"""High-level PyTorch / HuggingFace Transformer X-Ray scanner and report generator.

Auto-detects transformer blocks (``layers``, ``h``, ``blocks``), attention submodules,
and MLP submodules across HuggingFace causal LMs and custom PyTorch transformers,
collects activations in a single pass or memory-capped layer-by-layer streaming mode,
and builds a clean ``XRayReport`` with ``.summary()``, ``.to_markdown()``, and ``.to_dict()``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from .attention import ELPOAttentionResult, elpo_attention_geometry
from .geometry import (
    HodgeHolonomyResult,
    LayerGeometryResult,
    hodge_holonomy_audit,
    layer_entanglement_and_shattering,
)
from .neuron_lens import GoodfireNeuronLens, NeuronLensResult
from .sinks import SinkAuditResult, detect_sinks_and_outliers

ArrayLike = Union[np.ndarray, Tensor]


@dataclass
class XRayReport:
    """Comprehensive geometric, spectral, attention, and neuron-lens X-Ray report."""

    model_name: str
    n_layers_scanned: int
    layer_names: List[str]
    sinks: Dict[str, SinkAuditResult]
    geometry: Dict[str, LayerGeometryResult]
    holonomy: Optional[HodgeHolonomyResult]
    attention: Dict[str, ELPOAttentionResult] = field(default_factory=dict)
    neuron_lens: Optional[NeuronLensResult] = None
    streaming_mode: bool = False
    flagged_sink_layers: List[str] = field(default_factory=list)
    max_shattering_layer: Optional[str] = None
    max_shattering_score: float = 0.0

    def summary(self) -> str:
        """Plain-English executive summary of key findings."""
        lines: List[str] = [
            f"crystal-xray report for `{self.model_name}` ({self.n_layers_scanned} layers scanned"
            + (", layer-streaming)" if self.streaming_mode else ")")
        ]
        if self.flagged_sink_layers:
            worst = max(
                self.flagged_sink_layers,
                key=lambda k: self.sinks[k].sink_ratio,
            )
            ws = self.sinks[worst]
            bos_txt = (
                f", BOS={ws.bos_spike_ratio:.1f}x"
                if ws.bos_spike_ratio is not None
                else ""
            )
            lines.append(
                f"- Sinks/Outliers: {len(self.flagged_sink_layers)}/{self.n_layers_scanned} layers flagged "
                f"(worst: `{worst}` sigma_1/sigma_2={ws.sink_ratio:.1f}x{bos_txt}, diagnosis={ws.diagnosis})."
            )
        else:
            max_r = max((s.sink_ratio for s in self.sinks.values()), default=0.0)
            lines.append(
                f"- Sinks/Outliers: Clean across all {self.n_layers_scanned} layers "
                f"(max sigma_1/sigma_2={max_r:.2f}x)."
            )

        if self.geometry:
            mean_id = float(np.mean([g.intrinsic_dim for g in self.geometry.values()]))
            sh_vals = [
                g.shattering_score for g in self.geometry.values() if g.shattering_score is not None
            ]
            mean_sh = float(np.mean(sh_vals)) if sh_vals else 0.0
            lines.append(
                f"- Manifold Geometry: mean TwoNN intrinsic dim={mean_id:.2f}, "
                f"mean k-NN shattering={mean_sh:.3f}"
                + (
                    f" (peak `{self.max_shattering_layer}`={self.max_shattering_score:.3f})."
                    if self.max_shattering_layer
                    else "."
                )
            )

        if self.holonomy is not None:
            h = self.holonomy
            lines.append(
                f"- Hodge & Holonomy: grad={h.grad_frac:.3f}, curl={h.curl_frac:.3f}, "
                f"harm={h.harm_frac:.3f}, non-abelian holonomy={h.holonomy_error:.3f} "
                f"({'conservative' if h.is_conservative else 'entangled/cyclic'})."
            )

        if self.attention:
            mean_sym = float(np.mean([a.sym_energy_frac for a in self.attention.values()]))
            mean_skew = float(np.mean([a.skew_energy_frac for a in self.attention.values()]))
            mean_curl = float(np.mean([a.mean_triangle_curl for a in self.attention.values()]))
            lines.append(
                f"- ELPO Attention ({len(self.attention)} layers): "
                f"sym={100.0 * mean_sym:.1f}% / skew={100.0 * mean_skew:.1f}%, "
                f"mean curl={mean_curl:.4f}."
            )

        if self.neuron_lens is not None:
            nl = self.neuron_lens
            lines.append(
                f"- Goodfire Neuron Lens (`{nl.layer_name}`, D_ff={nl.d_ff}): "
                f"top neurons={nl.top_neurons[:5]}, "
                f"top pos/neg ratio={nl.top_pos_over_neg_ratio:.2f}x, "
                f"selectivity Gini={nl.gini_selectivity:.3f}."
            )
        return "\n".join(lines)

    def to_markdown(self) -> str:
        """Render a structured Markdown audit report."""
        out: List[str] = [f"# crystal-xray Audit: `{self.model_name}`", "", self.summary(), ""]

        out.append("## Layer Sinks, Spectral Rank & Manifold Geometry")
        out.append("")
        out.append(
            "| Layer | sigma1/sigma2 | BOS | Kurtosis | EffRank | ID (TwoNN) | Shattering | Polar Regime | Renyi gamma | Diagnosis |"
        )
        out.append("|---|---:|---:|---:|---:|---:|---:|---|---:|---|")
        for name in self.layer_names:
            s = self.sinks[name]
            g = self.geometry[name]
            bos_s = f"{s.bos_spike_ratio:.2f}x" if s.bos_spike_ratio is not None else "—"
            sh_s = f"{g.shattering_score:.3f}" if g.shattering_score is not None else "—"
            out.append(
                f"| `{name}` | {s.sink_ratio:.2f}x | {bos_s} | {s.excess_kurtosis:.2f} | "
                f"{s.effective_rank:.1f} | {g.intrinsic_dim:.2f} | {sh_s} | "
                f"{g.polar_regime} | {g.renyi_curvature:+.3f} | {s.diagnosis} |"
            )

        if self.holonomy is not None:
            h = self.holonomy
            out.extend(
                [
                    "",
                    "## Hodge-Helmholtz & Non-Abelian Layer Holonomy",
                    "",
                    f"- **Conservative Gradient Fraction:** `{h.grad_frac:.4f}`",
                    f"- **Local Curl Fraction:** `{h.curl_frac:.4f}`",
                    f"- **Harmonic Cycle Fraction:** `{h.harm_frac:.4f}`",
                    f"- **Mean Non-Abelian Loop Holonomy:** `{h.holonomy_error:.4f}` (max `{h.max_loop_holonomy:.4f}`)",
                    f"- **Sheaf Dirichlet Energy:** `{h.sheaf_dirichlet_energy:.4f}`",
                ]
            )

        if self.attention:
            out.extend(
                [
                    "",
                    "## ELPO Relational Attention (`S + A`)",
                    "",
                    "| Layer | Mode | Heads | Sym % | Skew % | Mean Curl | Entropy | Gini |",
                    "|---|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for name, a in self.attention.items():
                ent_s = f"{a.mean_entropy:.3f}" if a.mean_entropy is not None else "—"
                gini_s = f"{a.mean_gini:.3f}" if a.mean_gini is not None else "—"
                out.append(
                    f"| `{name}` | {a.mode} | {a.n_heads} | {100.0 * a.sym_energy_frac:.1f}% | "
                    f"{100.0 * a.skew_energy_frac:.1f}% | {a.mean_triangle_curl:.4f} | "
                    f"{ent_s} | {gini_s} |"
                )

        if self.neuron_lens is not None:
            nl = self.neuron_lens
            out.extend(
                [
                    "",
                    f"## Goodfire Native Neuron Lens (`{nl.layer_name}`)",
                    "",
                    f"- **Top Selective Neurons:** `{nl.top_neurons[:8]}`",
                    f"- **Top Pos/Neg Attribution Ratio:** `{nl.top_pos_over_neg_ratio:.2f}x`",
                    f"- **Selectivity Gini:** `{nl.gini_selectivity:.4f}`",
                ]
            )
            if nl.regime_mass_pct is not None:
                reg_str = ", ".join(f"{k}={v:.1f}%" for k, v in nl.regime_mass_pct.items())
                out.append(f"- **SwiGLU 3-Regime Attribution Mass:** {reg_str}")
            if nl.j_spine_stats is not None:
                out.append(
                    f"- **Contrastive J-Spine SNR:** `{nl.j_spine_stats['target_to_contrast_ratio']:.2f}x` "
                    f"(orth err `{nl.j_spine_stats['orthonormality_max_err']:.1e}`)"
                )
        return "\n".join(out)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "n_layers_scanned": int(self.n_layers_scanned),
            "layer_names": list(self.layer_names),
            "streaming_mode": bool(self.streaming_mode),
            "flagged_sink_layers": list(self.flagged_sink_layers),
            "max_shattering_layer": self.max_shattering_layer,
            "max_shattering_score": round(float(self.max_shattering_score), 4),
            "sinks": {k: v.to_dict() for k, v in self.sinks.items()},
            "geometry": {k: v.to_dict() for k, v in self.geometry.items()},
            "holonomy": self.holonomy.to_dict() if self.holonomy is not None else None,
            "attention": {k: v.to_dict() for k, v in self.attention.items()},
            "neuron_lens": self.neuron_lens.to_dict() if self.neuron_lens is not None else None,
        }


def scan_activations(
    layer_activations: Union[Sequence[ArrayLike], Mapping[str, ArrayLike]],
    *,
    attention_maps: Optional[Mapping[str, ArrayLike]] = None,
    ratio_threshold: float = 25.0,
    bos_ratio_threshold: float = 5.0,
    k_neighbors: int = 8,
    max_points: int = 256,
    model_name: str = "activations",
    streaming_mode: bool = False,
) -> XRayReport:
    """Run the full crystal-xray diagnostic suite directly on extracted layer activations."""
    if isinstance(layer_activations, Mapping):
        ordered: List[Tuple[str, ArrayLike]] = [(str(k), v) for k, v in layer_activations.items()]
    else:
        ordered = [(f"layer_{i}", v) for i, v in enumerate(layer_activations)]

    if not ordered:
        raise ValueError("layer_activations must contain at least one layer")

    layer_names = [name for name, _ in ordered]
    sinks: Dict[str, SinkAuditResult] = {}
    flagged: List[str] = []
    for name, arr in ordered:
        sa = detect_sinks_and_outliers(
            arr,
            ratio_threshold=ratio_threshold,
            bos_ratio_threshold=bos_ratio_threshold,
        )
        sinks[name] = sa
        if sa.sink_detected:
            flagged.append(name)

    ent_report = layer_entanglement_and_shattering(
        dict(ordered),
        k_neighbors=k_neighbors,
        max_points=max_points,
    )
    geom_dict = {lg.layer_name: lg for lg in ent_report.layers}

    hol: Optional[HodgeHolonomyResult] = None
    if len(ordered) >= 2:
        hol = hodge_holonomy_audit(
            [arr for _, arr in ordered],
            max_points=min(max_points, 192),
        )

    attn_dict: Dict[str, ELPOAttentionResult] = {}
    if attention_maps is not None:
        for k, a_mat in attention_maps.items():
            attn_dict[str(k)] = elpo_attention_geometry(a_mat)

    return XRayReport(
        model_name=model_name,
        n_layers_scanned=len(layer_names),
        layer_names=layer_names,
        sinks=sinks,
        geometry=geom_dict,
        holonomy=hol,
        attention=attn_dict,
        neuron_lens=None,
        streaming_mode=streaming_mode,
        flagged_sink_layers=flagged,
        max_shattering_layer=ent_report.max_shattering_layer,
        max_shattering_score=ent_report.max_shattering,
    )


def discover_transformer_layers(model: nn.Module) -> List[str]:
    """Auto-detect transformer block module names across HF and custom PyTorch models."""
    named = dict(model.named_modules())

    # Priority paths covering Llama/Qwen/Mistral/Gemma, multimodal wrappers, GPT-2, BERT, custom blocks
    container_paths = [
        "model.language_model.layers",
        "language_model.layers",
        "model.layers",
        "transformer.h",
        "gpt_neox.layers",
        "encoder.layers",
        "encoder.layer",
        "bert.encoder.layer",
        "roberta.encoder.layer",
        "decoder.layers",
        "transformer.encoder.layers",
        "layers",
        "blocks",
        "h",
    ]
    for path in container_paths:
        if path in named and isinstance(named[path], nn.ModuleList) and len(named[path]) > 0:
            return [f"{path}.{i}" for i in range(len(named[path]))]

    # Generic fallback: largest nn.ModuleList in the model
    best_path: Optional[str] = None
    best_len = 0
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > best_len:
            best_len = len(mod)
            best_path = name
    if best_path is not None and best_len > 0:
        return [f"{best_path}.{i}" for i in range(best_len)]

    # Final fallback: nn.Linear modules (excluding final head if multiple exist)
    linears = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    return linears[:-1] if len(linears) > 2 else linears


def _extract_first_tensor(obj: Any) -> Optional[Tensor]:
    if isinstance(obj, Tensor):
        return obj
    if isinstance(obj, (tuple, list)):
        for item in obj:
            if isinstance(item, Tensor):
                return item
    return None


def _extract_qk_weights_from_block(block: nn.Module) -> Optional[Tuple[Tensor, Tensor]]:
    """Extract per-head ``(W_q, W_k)`` shaped ``(H, d_h, D)`` from a transformer block if present."""
    attn = None
    for attr in ("self_attn", "attn", "attention"):
        sub = getattr(block, attr, None)
        if sub is not None:
            attn = sub
            break
    if attn is None:
        return None

    # Standard Llama / Qwen / Mistral / Gemma separate q_proj / k_proj
    if hasattr(attn, "q_proj") and hasattr(attn, "k_proj"):
        wq = getattr(attn.q_proj, "weight", None)
        wk = getattr(attn.k_proj, "weight", None)
        if isinstance(wq, Tensor) and isinstance(wk, Tensor) and wq.ndim == 2 and wk.ndim == 2:
            d_in = int(wq.shape[1])
            n_q = int(getattr(attn, "num_heads", getattr(attn, "n_heads", 0)) or 0)
            head_dim = int(getattr(attn, "head_dim", 0) or 0)
            if head_dim <= 0 and n_q > 0 and wq.shape[0] % n_q == 0:
                head_dim = int(wq.shape[0] // n_q)
            if head_dim > 0 and wq.shape[0] % head_dim == 0 and wk.shape[0] % head_dim == 0:
                hq = int(wq.shape[0] // head_dim)
                hk = int(wk.shape[0] // head_dim)
                # GQA: repeat K heads to match Q heads (or compare matched pairs)
                wq_h = wq.detach().float().view(hq, head_dim, d_in)
                wk_h = wk.detach().float().view(hk, head_dim, d_in)
                if hq != hk and hk > 0 and hq % hk == 0:
                    wk_h = wk_h.repeat_interleave(hq // hk, dim=0)
                if wq_h.shape == wk_h.shape:
                    return wq_h, wk_h
            # Fallback single-head matrix if equal shape
            if wq.shape == wk.shape:
                return wq.detach().float().unsqueeze(0), wk.detach().float().unsqueeze(0)

    # GPT-2 fused c_attn (Conv1D with weight shape (D, 3*D))
    if hasattr(attn, "c_attn"):
        w = getattr(attn.c_attn, "weight", None)
        if isinstance(w, Tensor) and w.ndim == 2 and w.shape[1] == 3 * w.shape[0]:
            d_in = int(w.shape[0])
            wf = w.detach().float()
            wq = wf[:, :d_in].T.contiguous()
            wk = wf[:, d_in : 2 * d_in].T.contiguous()
            n_h = int(getattr(attn, "num_heads", getattr(attn, "n_head", 1)) or 1)
            if n_h > 0 and d_in % n_h == 0:
                dh = d_in // n_h
                return wq.view(n_h, dh, d_in), wk.view(n_h, dh, d_in)
            return wq.unsqueeze(0), wk.unsqueeze(0)

    # BERT / RoBERTa / BGE attention.self.{query, key}
    attn_self = getattr(attn, "self", None)
    if attn_self is not None and hasattr(attn_self, "query") and hasattr(attn_self, "key"):
        wq = getattr(attn_self.query, "weight", None)
        wk = getattr(attn_self.key, "weight", None)
        if isinstance(wq, Tensor) and isinstance(wk, Tensor) and wq.shape == wk.shape and wq.ndim == 2:
            d_in = int(wq.shape[1])
            n_h = int(getattr(attn_self, "num_attention_heads", 1) or 1)
            if n_h > 0 and wq.shape[0] % n_h == 0:
                dh = int(wq.shape[0] // n_h)
                return wq.detach().float().view(n_h, dh, d_in), wk.detach().float().view(n_h, dh, d_in)
            return wq.detach().float().unsqueeze(0), wk.detach().float().unsqueeze(0)

    # PyTorch nn.MultiheadAttention (in_proj_weight shape (3*D, D))
    in_w = getattr(attn, "in_proj_weight", None)
    if isinstance(in_w, Tensor) and in_w.ndim == 2 and in_w.shape[0] == 3 * in_w.shape[1]:
        d_in = int(in_w.shape[1])
        wf = in_w.detach().float()
        wq = wf[:d_in]
        wk = wf[d_in : 2 * d_in]
        n_h = int(getattr(attn, "num_heads", 1) or 1)
        if n_h > 0 and d_in % n_h == 0:
            dh = d_in // n_h
            return wq.view(n_h, dh, d_in), wk.view(n_h, dh, d_in)
        return wq.unsqueeze(0), wk.unsqueeze(0)

    return None


def _run_forward(model: nn.Module, inputs: Any, *, request_attentions: bool = False) -> Any:
    if isinstance(inputs, dict):
        kw = dict(inputs)
        if request_attentions:
            kw.setdefault("output_attentions", True)
        try:
            return model(**kw)
        except TypeError:
            return model(**inputs)
    if isinstance(inputs, (tuple, list)) and not isinstance(inputs, Tensor):
        return model(*inputs)
    if request_attentions:
        try:
            return model(inputs, output_attentions=True)
        except TypeError:
            return model(inputs)
    return model(inputs)


@torch.no_grad()
def xray_model(
    model: nn.Module,
    inputs: Any,
    *,
    layers: Optional[Sequence[str]] = None,
    max_layers: Optional[int] = None,
    max_points: int = 256,
    k_neighbors: int = 8,
    ratio_threshold: float = 25.0,
    bos_ratio_threshold: float = 5.0,
    stream_layers: bool = False,
    capture_attention: bool = True,
    contrastive_inputs: Optional[Tuple[Any, Any]] = None,
    neuron_layer: Optional[str] = None,
    model_name: Optional[str] = None,
) -> XRayReport:
    """Attach lightweight forward hooks to any PyTorch/HF Transformer and run a full geometric X-Ray.

    Args:
        model: Any PyTorch or HuggingFace ``nn.Module``.
        inputs: Input tensor (e.g. ``input_ids`` or ``x``) or keyword dict (e.g. tokenizer output).
        layers: Explicit list of module names to inspect; auto-detected if ``None``.
        max_layers: Optional cap on the number of evenly sampled layers to audit.
        max_points: Max token vectors retained per layer for geometry calculations.
        k_neighbors: Neighborhood size for k-NN shattering and Lanczos polar graphs.
        ratio_threshold: Leading singular ratio ``sigma_1 / sigma_2`` sink trigger (default ``25.0``).
        stream_layers: If ``True``, hooks one layer at a time for minimal peak RAM/VRAM.
        capture_attention: If ``True``, runs ELPO ``S + A`` analysis on attention weights or QK projections.
        contrastive_inputs: Optional ``(inputs_a, inputs_b)`` pair to also run ``GoodfireNeuronLens``.
        neuron_layer: Optional target layer name for ``GoodfireNeuronLens``.
        model_name: Display label for the report.
    """
    named = dict(model.named_modules())
    discovered_layers = discover_transformer_layers(model)
    discovered_idx = {name: i for i, name in enumerate(discovered_layers)}
    all_target_layers = list(layers) if layers is not None else list(discovered_layers)
    if not all_target_layers:
        raise ValueError("No scannable layers found in model; pass explicit layers=[...]")
    for ln in all_target_layers:
        if ln not in named:
            raise KeyError(f"Layer {ln!r} not found in model")

    # Preserve each layer's true original index in the model before optional max_layers subsampling.
    all_target_entries: List[Tuple[int, str]] = [
        (discovered_idx.get(ln, i), ln) for i, ln in enumerate(all_target_layers)
    ]

    if max_layers is not None:
        max_l = int(max_layers)
        if max_l < 1:
            raise ValueError("max_layers must be >= 1")
        if len(all_target_entries) > max_l:
            pick = np.linspace(0, len(all_target_entries) - 1, max_l, dtype=np.int64)
            seen_idx: set[int] = set()
            target_entries: List[Tuple[int, str]] = []
            for p_i in pick.tolist():
                if p_i not in seen_idx:
                    seen_idx.add(p_i)
                    target_entries.append(all_target_entries[p_i])
        else:
            target_entries = all_target_entries
    else:
        target_entries = all_target_entries

    target_layers = [ln for _, ln in target_entries]

    m_name = model_name or getattr(getattr(model, "config", None), "_name_or_path", None) or type(model).__name__

    was_training = model.training
    model.eval()
    captured_acts: Dict[str, np.ndarray] = {}
    captured_attns: Dict[str, np.ndarray] = {}

    def _collect_attentions(out_obj: Any) -> None:
        attns = getattr(out_obj, "attentions", None)
        if attns is None or not isinstance(attns, (tuple, list)):
            return
        for orig_idx, ln in target_entries:
            if 0 <= orig_idx < len(attns):
                a_t = attns[orig_idx]
                if isinstance(a_t, Tensor):
                    captured_attns[ln] = a_t.detach().to(device="cpu", dtype=torch.float32).numpy()

    def _cap_and_store(name: str, tensor: Tensor) -> None:
        arr = tensor.detach().to(device="cpu", dtype=torch.float32).numpy()
        # Keep 3D (B, T, D) intact when modest so BOS position-0 detection works!
        if arr.ndim == 3 and arr.shape[0] * arr.shape[1] > max_points * 4:
            # Keep full sequence length for first batch items up to cap
            max_b = max(1, (max_points * 4) // max(1, arr.shape[1]))
            arr = arr[:max_b]
        captured_acts[name] = arr

    try:
        if stream_layers:
            # Memory-capped: hook strictly one layer per pass
            for idx, ln in enumerate(target_layers):
                holder: List[Tensor] = []

                def _single_hook(_m: nn.Module, _i: Any, out: Any) -> None:
                    t = _extract_first_tensor(out)
                    if t is not None:
                        holder.append(t.detach().to(device="cpu", dtype=torch.float32))

                handle = named[ln].register_forward_hook(_single_hook)
                try:
                    out = _run_forward(
                        model, inputs, request_attentions=(capture_attention and idx == 0)
                    )
                finally:
                    handle.remove()

                if holder:
                    _cap_and_store(ln, holder[0])

                if capture_attention and idx == 0:
                    _collect_attentions(out)
        else:
            # Fast single forward pass with hooks on all target layers
            handles: List[Any] = []
            try:
                for ln in target_layers:
                    def _make_hook(layer_key: str) -> Any:
                        def _hook(_m: nn.Module, _i: Any, out: Any) -> None:
                            t = _extract_first_tensor(out)
                            if t is not None and layer_key not in captured_acts:
                                _cap_and_store(layer_key, t)
                        return _hook

                    handles.append(named[ln].register_forward_hook(_make_hook(ln)))

                out = _run_forward(model, inputs, request_attentions=capture_attention)
            finally:
                for h in handles:
                    h.remove()

            if capture_attention:
                _collect_attentions(out)
    finally:
        if was_training:
            model.train()

    ordered_acts = {ln: captured_acts[ln] for ln in target_layers if ln in captured_acts}
    if not ordered_acts:
        raise RuntimeError("Forward hooks captured zero layer activations")

    report = scan_activations(
        ordered_acts,
        attention_maps=captured_attns if captured_attns else None,
        ratio_threshold=ratio_threshold,
        bos_ratio_threshold=bos_ratio_threshold,
        k_neighbors=k_neighbors,
        max_points=max_points,
        model_name=str(m_name),
        streaming_mode=stream_layers,
    )

    # Weight-space ELPO fallback for layers where runtime attention maps were not materialized
    # (e.g. SDPA/FlashAttention or hybrid DeltaNet + Attention models!)
    if capture_attention:
        for ln in ordered_acts:
            if ln in report.attention:
                continue
            qk = _extract_qk_weights_from_block(named[ln])
            if qk is not None:
                wq_h, wk_h = qk
                # Cap heads for fast interactive scanning on wide models
                if wq_h.shape[0] > 8:
                    wq_h = wq_h[:8]
                    wk_h = wk_h[:8]
                report.attention[ln] = elpo_attention_geometry(wq_h, wk_h)

    if contrastive_inputs is not None:
        inp_a, inp_b = contrastive_inputs
        lens = GoodfireNeuronLens()
        report.neuron_lens = lens.fit_model(
            model,
            inp_a,
            inp_b,
            target_layer=neuron_layer,
        )

    return report


__all__ = [
    "XRayReport",
    "discover_transformer_layers",
    "scan_activations",
    "xray_model",
]

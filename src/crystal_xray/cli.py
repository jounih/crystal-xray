"""Command-line interface for crystal-xray (``demo``, ``scan``, and ``commutator``)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .commutator import (
    compute_commutator_profile,
    make_builtin_commutator_suite,
    score_probe_commutativity,
)
from .neuron_lens import GoodfireNeuronLens, SurgicalIntervention
from .scanner import xray_model


class _DemoSwiGLUBlock(nn.Module):
    """Tiny SwiGLU Transformer block used by ``crystal-xray demo``."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        inject_bos_sink: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.mlp.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.mlp.down_proj = nn.Linear(d_ff, d_model, bias=False)
        self.inject_bos_sink = bool(inject_bos_sink)
        self.register_buffer("sink_axis", F.normalize(torch.ones(d_model), dim=0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.self_attn(h, h, h, need_weights=False)
        x = x + attn_out
        m = self.norm2(x)
        act = F.silu(self.mlp.gate_proj(m)) * self.mlp.up_proj(m)
        x = x + self.mlp.down_proj(act)
        if self.inject_bos_sink:
            out = x.clone()
            out[:, 0, :] = out[:, 0, :] + 650.0 * self.sink_axis.view(1, -1)
            return out
        return x


class _DemoTransformer(nn.Module):
    """Self-contained tiny SwiGLU Transformer for offline demos and smoke tests."""

    def __init__(
        self,
        vocab_size: int = 64,
        d_model: int = 32,
        n_heads: int = 4,
        d_ff: int = 64,
        n_layers: int = 4,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [
                _DemoSwiGLUBlock(
                    d_model,
                    n_heads,
                    d_ff,
                    inject_bos_sink=(i == 1),
                )
                for i in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.norm(x))


def _build_demo_model_and_batches(
    seed: int = 0,
) -> Tuple[_DemoTransformer, torch.Tensor, torch.Tensor, int]:
    torch.manual_seed(int(seed))
    model = _DemoTransformer(vocab_size=64, d_model=32, n_heads=4, d_ff=64, n_layers=4)
    planted_neuron = 7
    concept_dir = F.normalize(torch.randn(32), dim=0)

    # Plant a clean concept direction in token embeddings (tokens 4..19) & layer 2 neuron 7
    with torch.no_grad():
        model.tok_emb.weight[4:20] = model.tok_emb.weight[4:20] * 0.25 + 2.8 * concept_dir
        model.tok_emb.weight[20:40] = model.tok_emb.weight[20:40] * 0.25 - 1.2 * concept_dir
        blk = model.layers[2]
        blk.mlp.gate_proj.weight[planted_neuron] = 4.5 * concept_dir
        blk.mlp.up_proj.weight[planted_neuron] = 4.5 * concept_dir
        blk.mlp.down_proj.weight[:, planted_neuron] = 2.0 * model.lm_head.weight[5]

    batch_a = torch.randint(4, 20, (6, 16))
    batch_a[:, 0] = 1  # BOS token
    batch_b = torch.randint(20, 40, (6, 16))
    batch_b[:, 0] = 1
    return model, batch_a, batch_b, planted_neuron


def _cmd_demo(args: argparse.Namespace) -> int:
    model, batch_a, batch_b, planted = _build_demo_model_and_batches(seed=args.seed)
    report = xray_model(
        model,
        batch_a,
        contrastive_inputs=(batch_a, batch_b),
        neuron_layer="layers.2.mlp",
        model_name="DemoSwiGLUTransformer",
    )

    with torch.no_grad():
        base_logits = model(batch_a)
        top_n = report.neuron_lens.top_neurons[0] if report.neuron_lens else planted
        with SurgicalIntervention(
            model, "layers.2.mlp.down_proj", [top_n], mode="ablate", hook_point="input"
        ):
            abl_logits = model(batch_a)
        restored_logits = model(batch_a)

    shift = SurgicalIntervention.measure_shift(base_logits, abl_logits, target_token_id=5)
    restore_diff = float((restored_logits - base_logits).abs().max().item())

    if args.json:
        payload = report.to_dict()
        payload["surgery_demo"] = {
            "planted_neuron": planted,
            "detected_top_neuron": top_n,
            "shift": shift.to_dict(),
            "post_exit_max_diff": restore_diff,
        }
        print(json.dumps(payload, indent=2))
    else:
        print(report.to_markdown())
        print("")
        print("## Reversible Surgery Verification")
        print(
            f"- Planted concept neuron `{planted}` -> detected top neuron `{top_n}` "
            f"(KL shift={shift.kl_divergence:.4f}, target logit delta={shift.target_logit_delta:+.3f}, "
            f"post-exit diff={restore_diff:.1e})"
        )
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    target = str(args.model)
    if target == "demo":
        return _cmd_demo(args)

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except ImportError as exc:
        print(
            "Scanning a HuggingFace model requires `transformers`. "
            "Install with: pip install 'crystal-xray[hf]'",
            file=sys.stderr,
        )
        raise SystemExit(2) from exc

    device = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(target, local_files_only=args.local_only)
    model = AutoModelForCausalLM.from_pretrained(
        target,
        local_files_only=args.local_only,
        dtype=torch.float32 if device.type == "cpu" else torch.float16,
    ).to(device)
    model.eval()

    enc = tok(args.prompt, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}

    report = xray_model(
        model,
        enc,
        max_layers=args.max_layers,
        ratio_threshold=args.ratio_threshold,
        stream_layers=args.stream_layers,
        model_name=target,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.to_markdown())
    return 0


class _WhitespaceDemoTokenizer:
    """Minimal deterministic whitespace tokenizer for offline commutator CLI demos."""

    def __init__(self, texts: List[str]) -> None:
        vocab: Dict[str, int] = {"<unk>": 0}
        for txt in texts:
            for tok in txt.split():
                if tok not in vocab:
                    vocab[tok] = len(vocab)
        self.vocab = vocab
        self.inv_vocab = {v: k for k, v in vocab.items()}

    def __call__(self, text: str, add_special_tokens: bool = True, return_tensors: Optional[str] = None):
        _ = add_special_tokens
        ids = [self.vocab.get(tok, 0) for tok in text.split()]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, ids: List[int]) -> str:
        return " ".join(self.inv_vocab.get(int(i), "<unk>") for i in ids)


class _DemoCommutatorBlock(nn.Module):
    """Order-sensitive gated state-space block for offline commutator CLI demos."""

    def __init__(self, d_model: int, non_comm_strength: float = 1.0) -> None:
        super().__init__()
        self.proj_add = nn.Linear(d_model, d_model, bias=False)
        self.proj_gate = nn.Linear(d_model, d_model, bias=False)
        self.strength = float(non_comm_strength)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        state = torch.zeros((bsz, dim), dtype=x.dtype, device=x.device)
        outs: List[torch.Tensor] = []
        for t in range(seq_len):
            xt = x[:, t, :]
            gate = 1.0 + self.strength * 0.35 * torch.tanh(self.proj_gate(xt))
            state = state * gate + self.proj_add(xt)
            outs.append(state)
        return torch.stack(outs, dim=1)


class _DemoCommutatorModel(nn.Module):
    """Tiny two-layer causal model for ``crystal-xray commutator demo``."""

    def __init__(self, vocab_size: int, d_model: int = 16) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [
                _DemoCommutatorBlock(d_model, non_comm_strength=0.3),
                _DemoCommutatorBlock(d_model, non_comm_strength=1.0),
            ]
        )
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(x)


def _cmd_commutator(args: argparse.Namespace) -> int:
    target = str(args.model)
    pairs = make_builtin_commutator_suite()

    if target == "demo":
        torch.manual_seed(int(args.seed))
        all_texts = [p.prompt_ab for p in pairs] + [p.prompt_ba for p in pairs]
        tok = _WhitespaceDemoTokenizer(all_texts)
        model = _DemoCommutatorModel(vocab_size=len(tok.vocab), d_model=16)
        device = torch.device("cpu")
        model_label = "DemoCommutatorModel"
    else:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        except ImportError as exc:
            print(
                "Auditing a HuggingFace model requires `transformers`. "
                "Install with: pip install 'crystal-xray[hf]'",
                file=sys.stderr,
            )
            raise SystemExit(2) from exc

        device = torch.device(args.device)
        tok = AutoTokenizer.from_pretrained(target, local_files_only=args.local_only)
        model = AutoModelForCausalLM.from_pretrained(
            target,
            local_files_only=args.local_only,
            dtype=torch.float32 if device.type == "cpu" else torch.float16,
        ).to(device)
        model.eval()
        model_label = target

    layer_list = [s.strip() for s in args.layers.split(",") if s.strip()] if args.layers else None
    profile = compute_commutator_profile(
        model,
        tok,
        pairs,
        layers=layer_list,
        device=device,
        n_permutations=args.permutations,
        model_name=model_label,
    )
    scores = score_probe_commutativity(
        model,
        tok,
        pairs,
        target_layers=[profile.peak_separation_layer] if profile.peak_separation_layer else layer_list,
        device=device,
    )

    if args.json:
        payload = profile.to_dict()
        payload["top_ranked_probes"] = [s.to_dict() for s in scores[:8]]
        print(json.dumps(payload, indent=2))
    else:
        print(profile.to_markdown())
        print("")
        print("## Top Commutator-Ranked Probes")
        for s in scores[:6]:
            print(
                f"- #{s.rank} `{s.name}` ({s.label}/{s.domain}): "
                f"priority={s.priority_score:.4f}, angle={s.mean_angle_rad:.4f} rad"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="crystal-xray",
        description="Neural network geometry X-ray, sink auditing, Hodge holonomy, ELPO attention, and native neuron surgery.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run offline end-to-end demo on a tiny SwiGLU Transformer.")
    p_demo.add_argument("--seed", type=int, default=0)
    p_demo.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_demo.set_defaults(func=_cmd_demo)

    p_scan = sub.add_parser("scan", help="Scan a HuggingFace model or 'demo' checkpoint.")
    p_scan.add_argument("model", help="HuggingFace model id, local path, or 'demo'.")
    p_scan.add_argument(
        "--prompt",
        type=str,
        default="The eigenvalues of a real symmetric matrix are always real because",
    )
    p_scan.add_argument("--max-layers", type=int, default=None)
    p_scan.add_argument("--ratio-threshold", type=float, default=25.0)
    p_scan.add_argument("--stream-layers", action="store_true")
    p_scan.add_argument("--local-only", action="store_true")
    p_scan.add_argument("--device", type=str, default="cpu")
    p_scan.add_argument("--seed", type=int, default=0)
    p_scan.add_argument("--json", action="store_true")
    p_scan.set_defaults(func=_cmd_scan)

    p_comm = sub.add_parser(
        "commutator",
        help="Run Lie-bracket order-sensitivity commutator probing on a model or 'demo'.",
    )
    p_comm.add_argument("model", help="HuggingFace model id, local path, or 'demo'.")
    p_comm.add_argument(
        "--layers",
        type=str,
        default=None,
        help="Optional comma-separated module names to probe (auto-detected if omitted).",
    )
    p_comm.add_argument("--permutations", type=int, default=5000)
    p_comm.add_argument("--local-only", action="store_true")
    p_comm.add_argument("--device", type=str, default="cpu")
    p_comm.add_argument("--seed", type=int, default=0)
    p_comm.add_argument("--json", action="store_true")
    p_comm.set_defaults(func=_cmd_commutator)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
